import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import zipfile

from casahl.parallel_eval import main, read_services


class ParallelEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'sdk.zip').touch()
        (self.root / 'baseline').mkdir()
        self.cases = self.root / 'cases.json'
        self.cases.write_text(json.dumps({'cases': [
            {'case_id': f'target50-001-0{i}', 'match': {'task_name': 'PickPlaceCounterToCabinet'}}
            for i in range(4)]}))
        self.common = ['--sdk-zip', str(self.root / 'sdk.zip'), '--cases', str(self.cases),
                       '--baseline-cases', str(self.root / 'baseline'), '--output', str(self.root / 'results'),
                       '--num-shards', '4', '--dry-run']

    def run_node(self, first):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(self.common + ['--first-shard', str(first),
                 '--service', f'http://localhost:{1000 + first}', 'token1',
                 '--service', f'http://localhost:{1001 + first}', 'token2'])
        return json.loads(output.getvalue())

    def test_two_nodes_assign_disjoint_shards_and_collect_logs(self):
        a, b = self.run_node(0), self.run_node(2)
        self.assertEqual([r['shard'] for r in a['workers']], [0, 1])
        self.assertEqual([r['shard'] for r in b['workers']], [2, 3])
        self.assertNotEqual(a['log_directory'], b['log_directory'])
        for report in (a, b):
            self.assertEqual(report['failed_shards'], [])
            self.assertEqual(json.loads((Path(report['log_directory']) / 'summary.json').read_text())['workers'], report['workers'])
            for worker in report['workers']:
                log = (Path(report['log_directory']) / worker['log']).read_text()
                self.assertEqual(json.loads(log)['cases'], 1)
                self.assertNotIn('token', log)

    def test_sigterm_releases_both_episodes_and_case_locks(self):
        # Block during observation validation, after each SDK environment exists.
        with zipfile.ZipFile(self.root / 'sdk.zip', 'w') as sdk:
            sdk.writestr('robocasa_env_client/__init__.py', '')
            sdk.writestr('robocasa_env_client/client.py', '''
from pathlib import Path
import time

class Client:
    def __init__(self, url, token_file, timeout):
        self.directory = Path(token_file).parent

    def create(self, case_id, request_id):
        self.environment_id = case_id
        return self

    @property
    def metadata(self):
        (self.directory / (self.environment_id + '.ready')).touch()
        time.sleep(60)

    def close(self, environment_id):
        (self.directory / (environment_id + '.closed')).touch()
''')
        token = self.root / 'token'
        token.touch()
        cases = json.loads(self.cases.read_text())['cases'][:2]
        for case in cases:
            case['match']['suite'] = 'atomic_seen'
            baseline = self.root / 'baseline' / case['case_id']
            baseline.mkdir()
            (baseline / 'initial_metadata.json').write_text(
                json.dumps({'initial_state_verified': True, 'rgb_sha256': 'unused'}))
        self.cases.write_text(json.dumps({'cases': cases}))
        command = [sys.executable, '-m', 'casahl.parallel_eval', *self.common[:-1],
                   '--first-shard', '0', '--service', 'http://localhost:1000', str(token),
                   '--service', 'http://localhost:1001', str(token)]
        process = subprocess.Popen(command, start_new_session=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 30
            while len(list(self.root.glob('*.ready'))) < 2 and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(len(list(self.root.glob('*.ready'))), 2)
            process.terminate()
            _, stderr = process.communicate(timeout=15)
            self.assertEqual(process.returncode, 128 + signal.SIGTERM, stderr)
            for case in cases:
                self.assertTrue((self.root / (case['case_id'] + '.closed')).exists())
                directory = self.root / 'results' / case['case_id']
                self.assertFalse((directory / '.running').exists())
                self.assertEqual(json.loads((directory / 'summary.json').read_text())['status'], 'interrupted')
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout=5)

    def test_failure_reports_failed_shard_and_preserves_other_log(self):
        # With two cases and four shards, shard 0 succeeds and shard 2 has no cases.
        self.cases.write_text(json.dumps({'cases': [
            {'case_id': f'target50-001-0{i}', 'match': {'task_name': 'PickPlaceCounterToCabinet'}}
            for i in range(2)]}))
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit):
            main(self.common + ['--first-shard', '2', '--service', 'http://localhost:1002', 'token'])
        report = json.loads(output.getvalue())
        self.assertEqual(report['failed_shards'], [2])
        self.assertIn('no cases selected', (Path(report['log_directory']) / 'shard-0002.log').read_text())
        self.assertEqual(self.run_node(0)['failed_shards'], [])

    def test_rejects_overlapping_service_url_and_out_of_range_shards(self):
        for extra in ([ '--first-shard', '0', '--service', 'http://localhost:1', 'a',
                         '--service', 'http://localhost:1', 'b'],
                      [ '--first-shard', '4', '--service', 'http://localhost:1', 'a']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(self.common + extra)
        self.assertFalse((self.root / 'results').exists())

    def test_services_manifest_orders_slots_and_runs(self):
        services = [
            {'slot': 1, 'gpu': '1', 'port': 1001, 'url': 'http://localhost:1001', 'token_file': 'token1'},
            {'slot': 0, 'gpu': 0, 'port': 1000, 'url': 'http://localhost:1000', 'token_file': 'token0'},
        ]
        manifest = self.root / 'services.json'
        manifest.write_text(json.dumps(services))
        self.assertEqual(read_services(manifest), [('http://localhost:1000', str(self.root / 'token0')),
                                                   ('http://localhost:1001', str(self.root / 'token1'))])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(self.common + ['--first-shard', '0', '--services-file', str(manifest)])
        self.assertEqual([w['shard'] for w in json.loads(output.getvalue())['workers']], [0, 1])

        for change in ({'slot': 0}, {'gpu': '0'}, {'port': 1002}, {'slot': 2}):
            altered = [dict(x) for x in services]
            altered[0].update(change)
            manifest.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                read_services(manifest)

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(self.common + ['--first-shard', '0', '--services-file', str(manifest),
                                '--service', 'http://localhost:1', 'token'])

    def test_two_nodes_49_cases_round_robin_with_unequal_allocations(self):
        case_ids = [f'target50-001-{i:02d}' for i in range(49)]
        self.cases.write_text(json.dumps({'cases': [
            {'case_id': case_id, 'match': {'task_name': 'PickPlaceCounterToCabinet'}}
            for case_id in case_ids]}))
        arguments = self.common.copy()
        arguments[arguments.index('--num-shards') + 1] = '49'
        all_shards, assigned_cases = set(), set()
        for first, count in ((0, 25), (25, 24)):
            entries = []
            for slot in range(8):
                entries.extend(['--service', f'http://localhost:{1000 + slot}', f'token{slot}'])
            args = arguments + ['--first-shard', str(first), '--workers-per-service', '4',
                                '--local-shards', str(count), *entries]
            captured = []
            def fake_run(workers, output):
                captured.extend(workers)
                return self.root, {'workers': [], 'failed_shards': []}
            with mock.patch('casahl.parallel_eval.run_workers', side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
                main(args)
            self.assertEqual(len(captured), count)
            for offset, (shard, command) in enumerate(captured):
                self.assertEqual(shard, first + offset)
                self.assertNotIn(shard, all_shards)
                all_shards.add(shard)
                self.assertEqual(command[command.index('--shard-index') + 1], str(shard))
                self.assertEqual(command[command.index('--env-url') + 1], f'http://localhost:{1000 + offset % 8}')
                self.assertEqual(command[command.index('--token-file') + 1], f'token{offset % 8}')
                selected = set(case_ids[shard::49])
                self.assertTrue(selected.isdisjoint(assigned_cases))
                assigned_cases.update(selected)
        self.assertEqual(all_shards, set(range(49)))
        self.assertEqual(assigned_cases, set(case_ids))

    def test_shared_service_tail_and_invalid_capacity(self):
        services = ['--service', 'http://localhost:1000', 'a',
                    '--service', 'http://localhost:1001', 'b']
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(self.common + ['--first-shard', '1', '--workers-per-service', '2', *services])
        report = json.loads(output.getvalue())
        self.assertEqual([worker['shard'] for worker in report['workers']], [1, 2, 3])
        self.assertEqual(report['local_shards'], 3)
        for extra in (['--workers-per-service', '0'],
                      ['--workers-per-service', '1', '--local-shards', '3'],
                      ['--workers-per-service', '2', '--local-shards', '4']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(self.common + ['--first-shard', '1', *extra, *services])


if __name__ == '__main__':
    unittest.main()
