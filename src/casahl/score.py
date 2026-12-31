"""Score complete frozen cases; incomplete or incompatible results are errors."""
import argparse
import json
import hashlib
from pathlib import Path

from .batch_eval import DEVELOPMENT_CASES
from .evaluation import wilson_interval
from .target50 import load_cases


def score(cases, result_dir, selected, expected_manifest_sha=None):
    groups={}
    policy_identity=None
    for case_id in selected:
        file=Path(result_dir)/case_id/'summary.json'
        if not file.is_file():
            raise ValueError(f'missing result: {case_id}')
        result=json.loads(file.read_text())
        if result.get('case_id')!=case_id or result.get('status')!='completed' or result.get('max_control_steps')!=0:
            raise ValueError(f'case is incomplete or misidentified: {case_id}')
        if not isinstance(result.get('terminated'),bool) or not isinstance(result.get('truncated'),bool) or not (result['terminated'] or result['truncated']):
            raise ValueError(f'case has no official terminal flag: {case_id}')
        if not isinstance(result.get('steps'),int) or not 0 <= result['steps'] <= cases[case_id]['match']['official_horizon']:
            raise ValueError(f'case has invalid control step count: {case_id}')
        if not isinstance(result.get('runtime_versions'),dict):
            raise ValueError(f'case has no runtime identity: {case_id}')
        if not isinstance(result.get('success'),bool):
            raise ValueError(f'case has invalid success: {case_id}')
        expected_case_sha=hashlib.sha256(json.dumps(cases[case_id],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if result.get('case_sha256') != expected_case_sha or (expected_manifest_sha is not None and result.get('manifest_sha256') != expected_manifest_sha):
            raise ValueError(f'case or manifest fingerprint mismatch: {case_id}')
        identity=(result.get('policy_sha256'), result.get('manifest_sha256'),result.get('sdk_sha256'),result.get('runner_sha256'),
                  json.dumps(result.get('runtime_versions'),sort_keys=True),result.get('evaluation_label'))
        if None in identity or not identity[0] or not identity[1] or not identity[2]:
            raise ValueError(f'case has incomplete evaluation identity: {case_id}')
        if policy_identity is None: policy_identity=identity
        if identity!=policy_identity: raise ValueError('results mix policy, manifest, SDK, runtime, or evaluation label')
        group=groups.setdefault(cases[case_id]['match']['task_name'],[])
        group.append(result['success'])
    if not groups: raise ValueError('no results selected')
    report={}
    for task,values in groups.items():
        successes=sum(values);n=len(values)
        report[task]={'successes':successes,'episodes':n,'success_rate':successes/n,
                      'wilson_95':wilson_interval(successes,n)}
    n=sum(x['episodes'] for x in report.values());s=sum(x['successes'] for x in report.values())
    return {'policy_sha256':policy_identity[0],'manifest_sha256':policy_identity[1],
            'sdk_sha256':policy_identity[2],'runner_sha256':policy_identity[3],'runtime_versions':json.loads(policy_identity[4]),
            'evaluation_label':policy_identity[5], 'tasks':report,
            'overall':{'successes':s,'episodes':n,'episode_success_rate':s/n,
                       'task_mean_success_rate':sum(x['success_rate'] for x in report.values())/len(report)}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',default='PickPlaceCounterToCabinet')
    parser.add_argument('--include-development-cases',action='store_true')
    args=parser.parse_args(argv)
    cases=load_cases(args.cases)
    selected=[c for c in sorted(cases) if cases[c]['match']['task_name']==args.task and
              (args.include_development_cases or c not in DEVELOPMENT_CASES)]
    manifest_sha=hashlib.sha256(args.cases.read_bytes()).hexdigest()
    result=score(cases,args.results,selected,manifest_sha)
    expected='development' if args.include_development_cases else 'held_out_candidates'
    if result['evaluation_label']!=expected: raise ValueError('result label does not match selection')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f: json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result['overall']))


if __name__=='__main__': main()
