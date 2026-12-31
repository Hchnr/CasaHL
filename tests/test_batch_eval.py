import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import cv2
import numpy as np

from casahl import batch_eval
from casahl.batch_eval import load_baseline
from casahl.score import score

class ScoringTests(unittest.TestCase):
    def test_result_appearing_while_acquiring_lock_is_not_overwritten(self):
        # Simulate a competing worker finishing just before this worker's
        # successful lock acquisition, after setup but before artifact access.
        for resume, mismatch in ((False, False), (True, False), (True, True)):
            with self.subTest(resume=resume, mismatch=mismatch), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                sdk=root/'sdk.zip'; sdk.write_bytes(b'fake sdk')
                case={'case_id':'target50-test','command':'put it away',
                      'match':{'task_name':'PickPlaceCounterToCabinet','suite':'atomic_seen'}}
                cases=root/'cases.json'; cases.write_text(json.dumps({'cases':[case]}))
                directory=root/'out'/case['case_id']; directory.mkdir(parents=True)
                trace=directory/'trace.jsonl'; trace.write_text('original trace\n')
                source_dir=Path(batch_eval.__file__).parent
                identity={'case_id':case['case_id'],
                          'policy_sha256':batch_eval.fingerprint([source_dir/x for x in ('agent.py','controller.py','geometry.py','perception.py','policy.py')]),
                          'runner_sha256':batch_eval.fingerprint([source_dir/x for x in ('batch_eval.py','target50.py')]),
                          'manifest_sha256':hashlib.sha256(cases.read_bytes()).hexdigest(),
                          'case_sha256':hashlib.sha256(json.dumps(case,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                          'baseline_sha256':'baseline', 'sdk_sha256':hashlib.sha256(sdk.read_bytes()).hexdigest(),
                          'runtime_versions':{'opencv':cv2.__version__,'numpy':np.__version__,'python':sys.version.split()[0]},
                          'evaluation_label':'held_out_candidates','max_control_steps':0}
                if mismatch: identity['policy_sha256']='different'
                previous={**identity,'status':'completed'}
                summary_path=directory/'summary.json'
                real_open=os.open
                def complete_competitor(path, flags, mode=0o777):
                    self.assertEqual(Path(path),directory/'.running')
                    summary_path.write_text(json.dumps(previous))
                    return real_open(path,flags,mode)
                client_module=types.ModuleType('robocasa_env_client.client')
                client_module.Client=lambda *args,**kwargs: object()
                package=types.ModuleType('robocasa_env_client'); package.__path__=[]
                args=['--sdk-zip',str(sdk),'--cases',str(cases),'--baseline-cases',str(root/'baseline'),
                      '--env-url','http://localhost','--token-file',str(root/'token'),'--output',str(root/'out')]
                if resume: args.append('--resume')
                with mock.patch.dict(sys.modules,{'robocasa_env_client':package,'robocasa_env_client.client':client_module}), \
                     mock.patch.object(sys,'path',sys.path[:]), \
                     mock.patch.object(batch_eval,'load_baseline',return_value=('rgb','baseline')), \
                     mock.patch.object(batch_eval.os,'open',side_effect=complete_competitor), \
                     mock.patch.object(batch_eval,'run_case') as run, contextlib.redirect_stdout(io.StringIO()):
                    if resume and not mismatch:
                        batch_eval.main(args)
                    else:
                        with self.assertRaises(ValueError): batch_eval.main(args)
                    run.assert_not_called()
                self.assertEqual(json.loads(summary_path.read_text()),previous)
                self.assertEqual(trace.read_text(),'original trace\n')
                self.assertFalse((directory/'.running').exists())

    def test_canonical_rgb_baseline_checks_file_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=np.zeros((256,256,3),np.uint8)
            np.savez(root/'observation.npz', robot0_agentview_left=image,
                     robot0_eye_in_hand=image,robot0_agentview_right=image)
            digest=hashlib.sha256((root/'observation.npz').read_bytes()).hexdigest()
            scene={'case_id':'target50-test','snapshot_sha256':{'observation.npz':digest}}
            (root/'scene.json').write_text(json.dumps(scene))
            case={'case_id':'target50-test','match':{'scene_sha256':hashlib.sha256((root/'scene.json').read_bytes()).hexdigest()}}
            rgb,identity=load_baseline(root,case)
            self.assertEqual(rgb,hashlib.sha256(np.stack([image]*3).tobytes()).hexdigest())
            self.assertEqual(len(identity),64)
            (root/'observation.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'snapshot hash'):load_baseline(root,case)

    def test_score_requires_complete_matching_identity(self):
        cases={'target50-001-00':{'case_id':'target50-001-00','match':{'task_name':'task','official_horizon':10}},
               'target50-001-01':{'case_id':'target50-001-01','match':{'task_name':'task','official_horizon':10}}}
        with tempfile.TemporaryDirectory() as tmp:
            for case_id,case in cases.items():
                d=Path(tmp)/case_id;d.mkdir()
                obj={'case_id':case_id,'status':'completed','max_control_steps':0,'terminated':False,'truncated':True,'steps':10,'success':case_id.endswith('00'),
                     'case_sha256':hashlib.sha256(json.dumps(case,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                     'policy_sha256':'policy','manifest_sha256':'manifest','sdk_sha256':'sdk','runner_sha256':'runner',
                     'runtime_versions':{'numpy':'1'},'evaluation_label':'held_out_candidates'}
                (d/'summary.json').write_text(json.dumps(obj))
            result=score(cases,tmp,list(cases),'manifest')
            self.assertEqual(result['overall']['successes'],1)
            self.assertEqual(result['overall']['episode_success_rate'],.5)
            with self.assertRaisesRegex(ValueError,'fingerprint'): score(cases,tmp,list(cases),'wrong')
            d=Path(tmp)/'target50-001-01'/'summary.json';obj=json.loads(d.read_text());obj['status']='partial';d.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError,'incomplete'): score(cases,tmp,list(cases),'manifest')

if __name__=='__main__': unittest.main()
