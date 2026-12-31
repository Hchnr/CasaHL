"""Record a single native RoboCasa development episode for scripts/progress.py."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from casahl import batch_eval
from casahl.agent import CodePolicy
from casahl.target50 import CAMERAS


def run_episode(output, node, seed, split, max_steps, create_env, source_state):
    directory = output / f'node{node}' / f'seed{seed}'
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(batch_eval.__file__).parent
    policy_id = batch_eval.fingerprint(source / name for name in
        ('agent.py', 'controller.py', 'geometry.py', 'perception.py', 'policy.py'))
    env = create_env('PickPlaceCounterToCabinet', split=split, seed=seed,
                     camera_names=CAMERAS.copy(), camera_widths=256, camera_heights=256)
    try:
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        command = env.get_ep_meta()['lang']
        slots = env.robots[0].composite_controller._action_split_indexes
        expected = {'right': [0, 6], 'right_gripper': [6, 7], 'base': [7, 10], 'torso': [10, 11]}
        if {k: list(v) for k, v in slots.items()} != expected:
            raise ValueError('unexpected native Control12 action slots')
        policy = CodePolicy()
        with (directory / 'trace.jsonl').open('x') as trace:
            start = time.monotonic()
            for step in range(1, max_steps + 1):
                rgb = np.stack([obs[c + '_image'][::-1] for c in CAMERAS])
                action = policy.act(dict(command=command, state16=source_state(obs), rgb=rgb))[0]
                obs, _, done, _ = env.step(action.copy())
                row = dict(step=step, action=action.tolist(), diagnostics=policy.diagnostics(),
                           success=bool(env._check_success()), stage=policy.skill.stage.value,
                           error=policy.error, elapsed=time.monotonic() - start)
                print(json.dumps(row, allow_nan=False), file=trace, flush=True)
                if row['success'] or done or row['stage'] in ('failed', 'done'):
                    break
    finally:
        env.close()
    summary = {k: row[k] for k in ('step', 'success', 'elapsed', 'stage', 'error')}
    summary.update(seed=seed, split=split, max_steps=max_steps, policy_sha256=policy_id)
    batch_eval.atomic_json(directory / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--node', type=int, default=0)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--split', choices=('pretrain', 'target'), default='pretrain')
    parser.add_argument('--max-steps', type=int, default=750)
    args = parser.parse_args(argv)
    if args.max_steps < 1 or args.seed < 0 or args.node < 0:
        parser.error('max-steps must be positive and seed and node must be nonnegative')

    from robocasa.utils.env_utils import create_env
    from cosmos_framework.data.generator.action.robocasa_state import source_state_from_observation

    cv2.setNumThreads(1)
    result = run_episode(**vars(args), create_env=create_env, source_state=source_state_from_observation)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
