"""Optional two-service integration using the real SDK and fake physics endpoints."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from casahl.parallel_eval import main
from casahl.score import score

SDK = os.environ.get('CASAHL_TEST_SDK')


@unittest.skipUnless(SDK and Path(SDK).is_file(), 'set CASAHL_TEST_SDK to the reference SDK zip')
class ParallelSDKTests(unittest.TestCase):
    def test_two_services_execute_disjoint_cases_and_score_together(self):
        sys.path.insert(0, SDK)
        self.addCleanup(sys.path.remove, SDK)
        from robocasa_env_client import wire

        rgb = np.zeros((1, 3, 256, 256, 3), dtype=np.uint8)
        rgb_hash = hashlib.sha256(rgb[-1].tobytes()).hexdigest()
        state = np.array([0, 0, 0, 0, 0, 0, 1, .3, 0, .3, 1, 0, 0, 0, .025, -.025])

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, data, content_type):
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def observation(self, action=None):
                step = self.server.step
                meta = {'environment_id': 'world', 'case_id': self.server.case_id,
                        'task_name': 'PickPlaceCounterToCabinet', 'horizon': 1,
                        'camera_names': ['robot0_agentview_left', 'robot0_eye_in_hand', 'robot0_agentview_right'],
                        'control_frequency_hz': 20, 'success_check_interval': 1,
                        'step': step, 'episode': 1, 'initial_state_verified': True, 'rgb_sha256': rgb_hash,
                        'native_action_parts': {'right': [0, 6], 'right_gripper': [6, 7], 'base': [7, 10], 'torso': [10, 11]},
                        'success': False, 'terminated': False, 'truncated': step >= 1}
                arrays = {'rgb': rgb[-1], 'state16': state}
                if action is None:
                    arrays.update(history_rgb=rgb, state_history=state[None, :], history_steps=np.array([step]))
                else:
                    meta['success_last_checked_step'] = step
                    arrays.update(applied_actions=action, transition_steps=np.array([step]),
                                  transition_states=state[None, :])
                self.send(wire.encode(meta, arrays), wire.CONTENT_TYPE)

            def do_POST(self):
                data = self.rfile.read(int(self.headers['Content-Length']))
                if self.path == '/v1/environments':
                    self.server.case_id = json.loads(data)['case_id']
                    self.observation()
                else:
                    _, arrays = wire.decode(data)
                    self.server.step += 1
                    self.observation(arrays['actions'])

            def do_DELETE(self):
                self.server.closed_episode = True
                self.send(b'{}', 'application/json')

        servers = []
        threads = []
        try:
            for _ in range(2):
                server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
                server.step, server.closed_episode = 0, False
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                servers.append(server)
                threads.append(thread)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cases = [{'case_id': f'target50-001-0{i}', 'command': 'put the brown object into the cabinet',
                          'match': {'task_name': 'PickPlaceCounterToCabinet', 'official_horizon': 1, 'suite': 'atomic_seen'}}
                         for i in range(2)]
                manifest = root / 'cases.json'
                manifest.write_text(json.dumps({'cases': cases}))
                for case in cases:
                    baseline = root / 'baseline' / case['case_id']
                    baseline.mkdir(parents=True)
                    (baseline / 'initial_metadata.json').write_text(json.dumps({'initial_state_verified': True, 'rgb_sha256': rgb_hash}))
                token = root / 'token'
                token.write_text('test-only')
                args = ['--sdk-zip', SDK, '--cases', str(manifest), '--baseline-cases', str(root / 'baseline'),
                        '--output', str(root / 'out'), '--num-shards', '2', '--first-shard', '0']
                for server in servers:
                    args.extend(['--service', f'http://127.0.0.1:{server.server_port}', str(token)])
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    main(args)
                self.assertEqual(json.loads(output.getvalue())['failed_shards'], [])
                self.assertEqual({server.case_id for server in servers}, {case['case_id'] for case in cases})
                self.assertTrue(all(server.closed_episode for server in servers))
                by_id = {case['case_id']: case for case in cases}
                self.assertEqual(score(by_id, root / 'out', list(by_id))['overall']['episodes'], 2)
        finally:
            for server in servers:
                server.shutdown()
                server.server_close()
            for thread in threads:
                thread.join()


if __name__ == '__main__':
    unittest.main()
