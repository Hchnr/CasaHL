"""Report native pretrain rollouts against RoboCasa365 multi-task coverage.

Run `python -m casahl.benchmark ROOT [ROOT ...] --cases CASES.json`. Omit
`--cases` to use the installed RoboCasa dataset registry. Rates are fractions.
The standard protocol needs 50 runs per task. HexaShell's separate pretrain50
comparison requires its 30 test seeds per task. Protocol eligibility (e.g.,
held-out data isolation) still requires an independent review.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import fmean

from .target50 import load_cases


SUITES = {'atomic_seen': 18, 'composite_seen': 16, 'composite_unseen': 16}
ROLLOUTS = 50
FIXED_TEST_SEEDS = range(20, 50)


@dataclass(frozen=True)
class Task:
    suite: str
    horizon: int


def task_catalog(cases=None):
    """Map task names to suites and v1.0.1 horizons without using case indices."""
    if cases is None:
        from robocasa.utils.dataset_registry import (
            ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS, TARGET_TASKS,
        )
        datasets = {**ATOMIC_TASK_DATASETS, **COMPOSITE_TASK_DATASETS}
        catalog = {name: Task(suite, datasets[name]['horizon'])
                   for suite, names in TARGET_TASKS.items() for name in names}
    else:
        catalog = {}
        for case in load_cases(cases).values():
            meta = case['match']
            name = meta['task_name']
            task = Task(meta['suite'], meta['official_horizon'])
            if meta['split'] != 'pretrain' or catalog.setdefault(name, task) != task:
                raise ValueError(f'inconsistent pretrain metadata for {name}')
    if (Counter(task.suite for task in catalog.values()) != SUITES
            or any(not name or type(task.horizon) is not int or task.horizon < 1
                   for name, task in catalog.items())):
        raise ValueError('expected RoboCasa Target50 task metadata with valid horizons')
    return catalog


def read_native(roots, task=None):
    """Read one round of native summaries, including the old single-task format."""
    for root in roots:
        files = sorted(Path(root).rglob('seed*/summary.json'))
        if not files:
            raise ValueError(f'no native summaries under {root}')
        for path in files:
            row = json.loads(path.read_text())
            if path.parent.name != f"seed{row['seed']}":
                raise ValueError(f'seed mismatch in {path}')
            if task is not None and row.setdefault('task', task) != task:
                raise ValueError(f'task mismatch in {path}')
            yield row


def _aggregate(tasks):
    observed = [t for t in tasks if t['episodes']]
    complete = sum(t['complete'] for t in tasks)
    mean = fmean(t['success_rate'] for t in observed) if observed else None
    return dict(tasks=len(tasks), observed_tasks=len(observed), complete_tasks=complete,
                episodes=sum(t['episodes'] for t in tasks),
                successes=sum(t['successes'] for t in tasks),
                observed_task_mean=mean, score=mean if complete == len(tasks) else None)


def summarize(rows, catalog):
    """Count unique (task, seed) pairs and macro-average tasks, including failures."""
    if Counter(task.suite for task in catalog.values()) != SUITES:
        raise ValueError('incomplete Target50 task catalog')
    grouped = defaultdict(dict)
    policy = None
    observation_mode = None
    protocol = None
    for row in rows:
        name, seed = row.get('task'), row.get('seed')
        if name not in catalog or type(seed) is not int or seed < 0:
            raise ValueError(f'invalid task or seed: {name}, {seed}')
        if seed in grouped[name]:
            raise ValueError(f'duplicate seed for {name}: {seed}')
        split = row.get('split')
        if split not in ('pretrain', 'pretrain50') or row.get('status', 'completed') != 'completed':
            raise ValueError('expected completed pretrain records')
        label = row.get('protocol', split)
        digest = row.get('protocol_sha256')
        if (label not in ('pretrain', 'pretrain50') or (split == 'pretrain50' and label != split)
                or protocol not in (None, (label, digest))):
            raise ValueError('invalid or mixed evaluation protocols')
        protocol = label, digest
        mode = row.get('observation_mode', 'rgb')
        if mode not in ('rgb', 'rgbd') or observation_mode not in (None, mode):
            raise ValueError('invalid or mixed observation modes')
        observation_mode = mode
        version = row.get('policy_sha256')
        if not isinstance(version, str) or not version or policy not in (None, version):
            raise ValueError('missing or mixed policy fingerprints')
        policy = version
        limit, step = row.get('max_steps'), row.get('step')
        if (type(row.get('success')) is not bool or type(limit) is not int
                or type(step) is not int or not 1 <= step <= limit):
            raise ValueError(f'invalid result for {name}, seed {seed}')
        grouped[name][seed] = row
    if not grouped:
        raise ValueError('no native episodes')

    label, digest = protocol
    fixed = label == 'pretrain50'
    required = len(FIXED_TEST_SEEDS) if fixed else ROLLOUTS
    tasks = {}
    for name, task in sorted(catalog.items()):
        records = grouped[name].values()
        limits = {r['max_steps'] for r in records}
        if len(limits) > 1:
            raise ValueError(f'mixed step limits for {name}')
        count = len(records)
        wins = sum(r['success'] for r in records)
        # Early policy stops count as failures for development. Official-horizon
        # evaluation must keep stepping until success or the full time limit.
        complete = (count == required and limits == {task.horizon}
                    and (not fixed or (bool(digest) and grouped[name].keys() == set(FIXED_TEST_SEEDS)))
                    and all(r.get('full_horizon') is True for r in records)
                    and all(r['success'] or r['step'] == task.horizon for r in records))
        tasks[name] = dict(suite=task.suite, horizon=task.horizon, complete=complete,
                           successes=wins, episodes=count, success_rate=wins / count if count else None)

    suites = {suite: _aggregate([t for t in tasks.values() if t['suite'] == suite])
              for suite in SUITES}
    return dict(policy_sha256=policy, observation_mode=observation_mode, protocol=label,
                protocol_sha256=digest, split='pretrain', episodes_per_task=required,
                overall=_aggregate(tasks.values()), suites=suites, tasks=tasks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path, help='directories from a single round')
    parser.add_argument('--cases', type=Path, help='Target50 manifest for task metadata only')
    parser.add_argument('--task', help='supply the task for legacy single-task recordings')
    args = parser.parse_args(argv)
    report = summarize(read_native(args.roots, args.task), task_catalog(args.cases))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
