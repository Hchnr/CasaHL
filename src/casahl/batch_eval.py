"""Evaluate the code policy on selected frozen Target50 cases through the SDK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np

from .agent import CodePolicy
from .target50 import load_cases, run_case

DEVELOPMENT_CASES = frozenset({"target50-009-00"})


def fingerprint(paths):
    digest=hashlib.sha256()
    for path in paths:
        path=Path(path)
        digest.update(path.name.encode()+b'\0'+path.read_bytes()+b'\0')
    return digest.hexdigest()


def policy_fingerprint():
    source = Path(__file__).parent
    return fingerprint(source / name for name in (
        'agent.py', 'controller.py', 'geometry.py', 'perception.py', 'policy.py', 'depth.py',
        'kitchen.py', 'closing.py', 'drawer.py', 'faucet.py', 'plating.py', 'cabinet.py',
        'rack.py', 'button.py', 'fridge.py', 'kettle.py', 'stove.py', 'mixer.py'))


def atomic_json(path, data):
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def load_baseline(directory, case):
    """Read a verified RGB receipt or the reference frozen public RGB snapshot."""
    directory=Path(directory)
    metadata_path=directory/'initial_metadata.json'
    if metadata_path.is_file():
        data=metadata_path.read_bytes()
        baseline=json.loads(data)
        if baseline.get('initial_state_verified') is not True or not baseline.get('rgb_sha256'):
            raise ValueError('baseline lacks verified initial state or RGB hashes')
        return baseline['rgb_sha256'], hashlib.sha256(data).hexdigest()
    scene_path=directory/'scene.json'
    image_path=directory/'observation.npz'
    scene_bytes=scene_path.read_bytes()
    scene_hash=hashlib.sha256(scene_bytes).hexdigest()
    if scene_hash != case['match'].get('scene_sha256'):
        raise ValueError('frozen scene hash does not match manifest')
    scene=json.loads(scene_bytes)
    if scene.get('case_id') != case['case_id']:
        raise ValueError('frozen scene has wrong case id')
    image_hash=hashlib.sha256(image_path.read_bytes()).hexdigest()
    if image_hash != scene.get('snapshot_sha256',{}).get('observation.npz'):
        raise ValueError('frozen RGB snapshot hash does not match scene')
    with np.load(image_path,allow_pickle=False) as source:
        images=np.stack([source[name] for name in ('robot0_agentview_left','robot0_eye_in_hand','robot0_agentview_right')])
    if images.shape != (3,256,256,3) or images.dtype != np.uint8:
        raise ValueError('frozen RGB snapshot has unexpected shape or dtype')
    rgb_hash=hashlib.sha256(np.ascontiguousarray(images).tobytes()).hexdigest()
    identity=hashlib.sha256((scene_hash+image_hash).encode()).hexdigest()
    return rgb_hash,identity


def main(argv=None):
    def interrupted(signum, _frame):
        # A second SIGTERM must not interrupt SDK close or case lock release.
        signal.signal(signum, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        return _evaluate(argv)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _evaluate(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk-zip',type=Path,required=True)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--baseline-cases',type=Path,required=True)
    parser.add_argument('--env-url',required=True)
    parser.add_argument('--token-file',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',default='PickPlaceCounterToCabinet')
    parser.add_argument('--case',action='append',default=[])
    parser.add_argument('--num-shards',type=int,default=1)
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--max-control-steps',type=int,default=0)
    parser.add_argument('--include-development-cases',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--record-video',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    if args.num_shards<1 or not 0<=args.shard_index<args.num_shards or args.max_control_steps<0:
        parser.error('invalid shard or max-control-steps')
    if args.task != 'PickPlaceCounterToCabinet':
        parser.error('the code policy currently supports PickPlaceCounterToCabinet only')
    cases=load_cases(args.cases)
    if args.case and not set(args.case)<=cases.keys():
        parser.error('one or more requested cases do not exist')
    selected=[c for c in sorted(cases) if cases[c]['match']['task_name']==args.task and (not args.case or c in args.case)]
    if not args.include_development_cases:
        selected=[c for c in selected if c not in DEVELOPMENT_CASES]
    selected=selected[args.shard_index::args.num_shards]
    if not selected:
        parser.error('no cases selected')
    # Development cases were inspected when implementing perception; do not
    # silently label a run containing them as a held-out result.
    label='development' if args.include_development_cases else 'held_out_candidates'
    source_dir=Path(__file__).parent
    policy_id=policy_fingerprint()
    runner_id=fingerprint([source_dir/x for x in ('batch_eval.py','target50.py')])
    manifest_sha=hashlib.sha256(args.cases.read_bytes()).hexdigest()
    runtime_versions={'opencv':cv2.__version__,'numpy':np.__version__,'python':sys.version.split()[0]}
    sdk_sha=hashlib.sha256(args.sdk_zip.read_bytes()).hexdigest() if not args.dry_run else None
    print(json.dumps({'task':args.task,'cases':len(selected),'case_ids':selected,
                      'label':label,'policy_sha256':policy_id,'manifest_sha256':manifest_sha}),flush=True)
    if args.dry_run:
        return
    sys.path.insert(0,str(args.sdk_zip.resolve(strict=True)))
    from robocasa_env_client.client import Client
    client=Client(args.env_url,token_file=args.token_file,timeout=600)
    args.output.mkdir(parents=True,exist_ok=True)
    failures=0
    for case_id in selected:
        case=cases[case_id]
        directory=args.output/case_id
        directory.mkdir(parents=True,exist_ok=True)
        summary_path=directory/'summary.json'
        case_digest=hashlib.sha256(json.dumps(case,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        baseline_rgb,baseline_sha=load_baseline(args.baseline_cases/case_id,case)
        identity={'case_id':case_id,'policy_sha256':policy_id,'manifest_sha256':manifest_sha,'case_sha256':case_digest,
                  'baseline_sha256':baseline_sha,'sdk_sha256':sdk_sha,'runner_sha256':runner_id,'runtime_versions':runtime_versions,
                  'evaluation_label':label,'max_control_steps':args.max_control_steps}
        lock=directory/'.running'
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        except FileExistsError:
            raise RuntimeError(f'{case_id}: run lock exists: {lock}') from None
        os.close(fd)
        try:
            # The result can appear while another worker is acquiring the lock.
            # Check it only while holding the lock, before opening any artifacts.
            if summary_path.exists():
                previous=json.loads(summary_path.read_text())
                if any(previous.get(k)!=v for k,v in identity.items()):
                    raise ValueError(f'{case_id}: existing result has a different evaluation identity')
                if not args.resume:
                    raise ValueError(f'{case_id}: result exists; use --resume or a new directory')
                if previous.get('status')=='completed':
                    print(f'{case_id}: already completed',flush=True)
                    continue
            summary={**identity,'task':args.task,'suite':case['match']['suite'],'status':'started'}
            video=None
            try:
                if args.record_video:
                    video=cv2.VideoWriter(str(directory/'left.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(256,256))
                    if not video.isOpened(): raise RuntimeError('cannot initialize video writer')
                with (directory/'trace.jsonl').open('w') as trace_file:
                    def trace(row,rgb):
                        trace_file.write(json.dumps(row,allow_nan=False)+'\n')
                        if video is not None: video.write(cv2.cvtColor(rgb[0],cv2.COLOR_RGB2BGR))
                    result=run_case(client,case,CodePolicy(),baseline_rgb,args.max_control_steps,trace)
                summary.update(result)
            except (SystemExit, KeyboardInterrupt):
                summary.update(status='interrupted')
                raise
            except Exception as exc:
                failures+=1
                summary.update(status='failed',error_type=type(exc).__name__)
                if type(exc) in (ValueError, FileNotFoundError):
                    summary['error']=str(exc)[:300]
                # Network exceptions may contain private endpoints, so do not save them.
            finally:
                if video is not None: video.release()
                atomic_json(summary_path,summary)
        finally:
            lock.unlink(missing_ok=True)
        print(json.dumps({'case_id':case_id,'status':summary['status'],'steps':summary.get('steps'),
                          'success':summary.get('success'),'error_type':summary.get('error_type')}),flush=True)
    if failures:
        raise SystemExit(f'{failures} cases failed; inspect individual summaries and retry with --resume')


if __name__=='__main__': main()
