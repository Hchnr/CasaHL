import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from casahl.batch_eval import load_baseline
from casahl.score import score

class ScoringTests(unittest.TestCase):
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
