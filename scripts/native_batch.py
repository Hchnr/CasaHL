"""Run independent RoboCasa environments in a bounded pool on each node."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from casahl.benchmark import task_catalog
from casahl.simulator_launcher import gpu_devices


def partition(catalog, tasks, seeds, nodes, rank):
    """Spread each task across nodes even when the task count is even."""
    if nodes < 1 or not 0 <= rank < nodes:
        raise ValueError('invalid node count or rank')
    if len(tasks) != len(set(tasks)) or not tasks or not set(tasks) <= catalog.keys():
        raise ValueError('expected unique tasks from the benchmark catalog')
    if not seeds or seeds[0] < 0:
        raise ValueError('empty or negative seed range')
    jobs = [(task, seed) for i, seed in enumerate(seeds)
            for j, task in enumerate(tasks) if (i + j) % nodes == rank]
    # Run the long episodes first so a single slow task cannot dominate the tail.
    jobs.sort(key=lambda item: -catalog[item[0]].horizon)
    return jobs


def run(args, catalog, devices, jobs):
    directory = args.output / '_logs' / f'node{args.rank}'
    directory.mkdir(exist_ok=False, parents=True)
    queue = deque(jobs)
    script = Path(__file__).with_name('native_episode.py')
    failed = []
    started = time.monotonic()

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
                   MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1',
                   OPENCV_FOR_THREADS_NUM='1')
        while True:
            try:
                task, seed = queue.popleft()
            except IndexError:
                return
            horizon = catalog[task].horizon
            command = [sys.executable, '-u', str(script), '--node', str(args.rank),
                       '--output', str(args.output / task), '--seed', str(seed),
                       '--observation-mode', args.observation_mode, '--task', task,
                       '--max-steps', str(min(args.dev_steps, horizon) if args.dev_steps else horizon)]
            if not args.dev_steps:
                command.append('--full-horizon')
            if args.pretrain50:
                command.extend(['--pretrain50', str(args.pretrain50)])
            launched = time.monotonic()
            with (directory / f'{task}-{seed}.log').open('x') as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL)
            finished = time.monotonic()
            if result.returncode:
                failed.append((task, seed))
            print(json.dumps(dict(task=task, seed=seed, gpu=gpu, exit=result.returncode,
                                  rank=args.rank, jobs=len(jobs), wall_seconds=finished - launched,
                                  node_elapsed_seconds=finished - started)), flush=True)

    slots = devices * args.workers_per_gpu
    with ThreadPoolExecutor(max_workers=min(len(jobs), len(slots))) as pool:
        list(pool.map(worker, slots))
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, help='task metadata only, defaults to installed RoboCasa')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-count', type=int, default=1)
    parser.add_argument('--workers-per-gpu', type=int, default=1)
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--seeds', nargs=2, type=int, required=True, metavar=('FIRST', 'LAST'))
    parser.add_argument('--pretrain50', type=Path)
    parser.add_argument('--observation-mode', choices=('rgb', 'rgbd'), default='rgb')
    parser.add_argument('--dev-steps', type=int, default=0, help='enable development early stops and step cap')
    parser.add_argument('--dry-run', action='store_true')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--task', action='append')
    group.add_argument('--all-tasks', action='store_true')
    args = parser.parse_args(argv)
    if args.gpu_count < 1 or args.workers_per_gpu < 1 or args.dev_steps < 0:
        parser.error('invalid GPU, concurrency or step count')
    if args.pretrain50 and not args.pretrain50.is_file():
        parser.error('missing fixed-kitchen protocol metadata')
    catalog = task_catalog(args.cases)
    tasks = sorted(catalog) if args.all_tasks else args.task
    seeds = range(args.seeds[0], args.seeds[1] + 1)
    jobs = partition(catalog, tasks, seeds, args.nodes, args.rank)
    if not jobs:
        parser.error('empty node assignment')
    if args.dry_run:
        print(json.dumps(dict(rank=args.rank, count=len(jobs), jobs=jobs)))
        return
    failures = run(args, catalog, gpu_devices(args.gpu_count), jobs)
    if failures:
        raise SystemExit(f'failed episodes on node {args.rank}: {failures}')


if __name__ == '__main__':
    main()
