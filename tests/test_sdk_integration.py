"""Optional protocol integration against the actual reference SDK and a fake server."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

SDK=os.environ.get('CASAHL_TEST_SDK')


@unittest.skipUnless(SDK and Path(SDK).is_file(), 'set CASAHL_TEST_SDK to the reference SDK zip')
class SDKIntegrationTests(unittest.TestCase):
    def test_full_cli_against_reference_client_and_fake_environment(self):
        sys.path.insert(0,SDK)
        from robocasa_env_client import wire
        cameras=['robot0_agentview_left','robot0_eye_in_hand','robot0_agentview_right']
        state=np.array([0,0,0,0,0,0,1,.3,0,.3,1,0,0,0,.025,-.025],dtype=np.float64)
        rgb=np.zeros((1,3,256,256,3),dtype=np.uint8)
        rgb_hash=hashlib.sha256(rgb[-1].tobytes()).hexdigest()
        class Handler(BaseHTTPRequestHandler):
            step=0
            step_options=[]
            closed=False
            def log_message(self,*args): pass
            def send(self, data, content_type):
                self.send_response(200);self.send_header('Content-Type',content_type)
                self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            def observation(self, action=None):
                step=type(self).step
                meta={'environment_id':'world','case_id':'target50-test','task_name':'PickPlaceCounterToCabinet',
                      'horizon':3,'camera_names':cameras,'control_frequency_hz':20,'success_check_interval':1,
                      'step':step,'episode':1,'native_action_parts':{'right':[0,6], 'right_gripper':[6,7], 'base':[7,10], 'torso':[10,11]},'initial_state_verified':True,'rgb_sha256':rgb_hash,
                      'success':False,'terminated':False,'truncated':step>=3}
                arrays={'rgb':rgb[-1],'state16':state}
                if action is None:
                    arrays.update(history_rgb=rgb,state_history=state[None,:],history_steps=np.array([step]))
                else:
                    meta['success_last_checked_step']=step
                    arrays.update(applied_actions=action,transition_steps=np.array([step]),transition_states=state[None,:])
                self.send(wire.encode(meta,arrays),wire.CONTENT_TYPE)
            def do_POST(self):
                n=int(self.headers['Content-Length']);data=self.rfile.read(n)
                if self.path=='/v1/environments':
                    self.observation()
                else:
                    options,arrays=wire.decode(data)
                    type(self).step_options.append(options)
                    type(self).step+=1;self.observation(arrays['actions'])
            def do_DELETE(self):
                type(self).closed=True;self.send(b'{}','application/json')
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);case={'case_id':'target50-test','command':'put the brown object into the cabinet',
                    'match':{'task_name':'PickPlaceCounterToCabinet','official_horizon':3,'suite':'atomic_seen'}}
                cases=root/'cases.json';cases.write_text(json.dumps({'cases':[case]}))
                baseline=root/'baseline'/case['case_id'];baseline.mkdir(parents=True)
                (baseline/'initial_metadata.json').write_text(json.dumps({'initial_state_verified':True,'rgb_sha256':rgb_hash}))
                token=root/'token';token.write_text('test-only')
                out=root/'outputs'
                env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[1]/'src')}
                cmd=[sys.executable,'-m','casahl.batch_eval','--sdk-zip',SDK,'--cases',str(cases),
                     '--baseline-cases',str(root/'baseline'),'--env-url',f'http://127.0.0.1:{server.server_port}',
                     '--token-file',str(token),'--output',str(out)]
                completed=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=60)
                self.assertEqual(completed.returncode,0,completed.stderr)
                summary=json.loads((out/case['case_id']/'summary.json').read_text())
                self.assertEqual(summary['status'],'completed');self.assertFalse(summary['success'])
                self.assertEqual(summary['steps'],3);self.assertTrue(Handler.closed)
                self.assertEqual([o['expected_step'] for o in Handler.step_options], [0, 1, 2])
                for options in Handler.step_options:
                    self.assertIs(options['include_history'], False)
                    self.assertIs(options['return_transitions'], False)
                    self.assertIs(options['include_simulator_state'], False)
                rows=[json.loads(row) for row in (out/case['case_id']/'trace.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),3)
                self.assertGreaterEqual(rows[0]['policy_seconds'],0)
                self.assertEqual(rows[0]['diagnostics']['perception'],'failed')
                score_file=root/'score.json'
                scored=subprocess.run([sys.executable,'-m','casahl.score','--cases',str(cases),'--results',str(out),
                                       '--output',str(score_file)],env=env,capture_output=True,text=True,timeout=30)
                self.assertEqual(scored.returncode,0,scored.stderr)
                self.assertEqual(json.loads(score_file.read_text())['overall']['episodes'],1)
        finally:
            server.shutdown();server.server_close();thread.join()

if __name__=='__main__': unittest.main()
