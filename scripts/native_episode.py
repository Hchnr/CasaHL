"""Record a single native RoboCasa development episode for scripts/progress.py."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from casahl import batch_eval
from casahl.kitchen import KitchenPolicy
from casahl.target50 import CAMERAS


def public_state(obs):
    """Encode only the five public PandaOmron proprioception fields."""
    fields = ('base_pos', 'base_quat', 'base_to_eef_pos', 'base_to_eef_quat', 'gripper_qpos')
    parts = [np.asarray(obs['robot0_' + name], dtype=float) for name in fields]
    if [p.shape for p in parts] != [(3,), (4,), (3,), (4,), (2,)]:
        raise ValueError('expected PandaOmron State16 sensor dimensions')
    return np.concatenate(parts)


def run_episode(output, node, seed, split, max_steps, create_env, source_state,
                task='PickPlaceCounterToCabinet', observation_mode='rgb',
                full_horizon=False, record_every=0, pretrain50=None):
    """Reset one pretrain or development kitchen. Never pass env to the policy."""
    if observation_mode == 'rgbd':
        from robosuite.utils.camera_utils import get_real_depth_map
    protocol = None
    options = {'split': split}
    if pretrain50 is not None:
        from casahl.pretrain50 import load_protocol
        if split != 'pretrain':
            raise ValueError('fixed kitchen episodes require the pretrain split')
        protocol = load_protocol(pretrain50)
        options = protocol.create_options()
    directory = output / f'node{node}' / f'seed{seed}'
    directory.mkdir(parents=True, exist_ok=False)
    policy_id = batch_eval.policy_fingerprint()
    creating = time.monotonic()
    env = create_env(task, seed=seed, camera_depths=observation_mode == 'rgbd',
                     camera_names=CAMERAS.copy(), camera_widths=256, camera_heights=256, **options)
    try:
        if protocol:
            obs = protocol.reset(env, task, seed)
        else:
            env.rng = np.random.default_rng(seed)
            obs = env.reset()
        command = env.get_ep_meta()['lang']
        slots = env.robots[0].composite_controller._action_split_indexes
        expected = {'right': [0, 6], 'right_gripper': [6, 7], 'base': [7, 10], 'torso': [10, 11]}
        if {k: list(v) for k, v in slots.items()} != expected:
            raise ValueError('unexpected native Control12 action slots')
        policy = KitchenPolicy()
        with (directory / 'trace.jsonl').open('x') as trace:
            start = time.monotonic()
            for step in range(1, max_steps + 1):
                rgb = np.stack([obs[c + '_image'][::-1] for c in CAMERAS])
                public = dict(command=command, state16=source_state(obs), rgb=rgb)
                if observation_mode == 'rgbd':
                    raw = np.stack([obs[c + '_depth'][::-1, :, 0] for c in CAMERAS])
                    public['depth'] = get_real_depth_map(env.sim, raw)
                if record_every and (step - 1) % record_every == 0:
                    cv2.imwrite(str(directory / f'frame-{step:04d}.jpg'), np.hstack(rgb)[:, :, ::-1])
                    if step == 1:
                        np.savez(directory / 'initial.npz', **public)
                action = np.asarray(policy.act(public))
                if (action.shape != (1, 12) or not np.isfinite(action).all()
                        or np.max(np.abs(action)) > 1):
                    raise ValueError('expected a bounded Control12 action')
                action = action[0]
                obs, _, done, _ = env.step(action.copy())
                row = dict(step=step, action=action.tolist(), diagnostics=policy.diagnostics(),
                           success=bool(env._check_success()), stage=policy.skill.stage.value,
                           error=policy.error, elapsed=time.monotonic() - start)
                print(json.dumps(row, allow_nan=False), file=trace, flush=True)
                if row['success'] or done or (not full_horizon and row['stage'] in ('failed', 'done')):
                    break
    finally:
        env.close()
    summary = {k: row[k] for k in ('step', 'success', 'elapsed', 'stage', 'error')}
    summary.update(seed=seed, split=split, task=task, max_steps=max_steps, policy_sha256=policy_id,
                   observation_mode=observation_mode, full_horizon=full_horizon,
                   setup_seconds=start - creating)
    if protocol:
        summary.update(protocol='pretrain50', protocol_sha256=protocol.source_sha256)
    batch_eval.atomic_json(directory / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--node', type=int, default=0)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--split', choices=('pretrain', 'target'), default='pretrain')
    parser.add_argument('--task', default='PickPlaceCounterToCabinet')
    parser.add_argument('--observation-mode', choices=('rgb', 'rgbd'), default='rgb')
    parser.add_argument('--record-every', type=int, default=0, help='development image interval')
    parser.add_argument('--full-horizon', action='store_true', help='keep stepping after policy termination')
    parser.add_argument('--pretrain50', type=Path, help='use a local fixed-kitchen protocol metadata file')
    parser.add_argument('--max-steps', type=int, default=750)
    args = parser.parse_args(argv)
    if args.max_steps < 1 or args.seed < 0 or args.node < 0 or args.record_every < 0:
        parser.error('max-steps must be positive and seed and node must be nonnegative')

    from robocasa.utils.env_utils import create_env
    cv2.setNumThreads(1)
    result = run_episode(**vars(args), create_env=create_env, source_state=public_state)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
