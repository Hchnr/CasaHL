"""Summarize a completed evaluation or a fixed range of development seeds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from casahl.batch_eval import DEVELOPMENT_CASES
from casahl.score import score
from casahl.target50 import load_cases


def measurements(trace, summary=None):
    stages = set()
    seen, released, count = False, False, 0
    with trace.open() as source:
        for row in map(json.loads, source):
            step = row['step']
            if step != count + int(summary is None):
                raise ValueError(f'non-consecutive steps in {trace}')
            count += 1
            stages.add(row['stage'])
            seen |= row['diagnostics'].get('perception') == 'accepted'
            released |= 'lift' in stages and row['action'][6] < 0 and row['stage'] != 'failed'
    if not count or (summary is not None and count != summary['steps']):
        raise ValueError(f'incomplete trace in {trace}')
    if summary is None:
        log = trace.parent.with_suffix('.log').read_text().splitlines()
        if not log or "'success':" not in log[-1]:
            raise ValueError(f'no normal development exit for {trace}')
        success, seconds = row['success'], row['elapsed']
    else:
        success, seconds = summary['success'], summary['elapsed_seconds']
    return dict(success=success, seen=seen, grasp='grasp' in stages, lift='lift' in stages,
                carry=bool(stages & {'retract', 'transport'}), release=released,
                steps=count, seconds=seconds, final=row['stage'])


def collect(path, manifest=None, seeds=None):
    if manifest:
        cases = load_cases(manifest)
        ids = sorted(k for k, c in cases.items() if k not in DEVELOPMENT_CASES and
                     c['match']['task_name'] == 'PickPlaceCounterToCabinet')
        report = score(cases, path, ids, hashlib.sha256(manifest.read_bytes()).hexdigest())
        if report['evaluation_label'] != 'held_out_candidates':
            raise ValueError('unexpected evaluation label')
        return [measurements(path / k / 'trace.jsonl', json.loads((path / k / 'summary.json').read_text()))
                for k in ids]
    traces = sorted(path.glob('node*/seed*/trace.jsonl'))
    expected = {f'seed{i}' for i in range(seeds[0], seeds[1]+1)}
    if not expected or len(traces) != len(expected) or {t.parent.name for t in traces} != expected:
        raise ValueError('missing, extra or duplicate development seeds')
    return [measurements(t) for t in traces]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--cases', type=Path)
    source.add_argument('--seeds', type=int, nargs=2, metavar=('FIRST', 'LAST'))
    args = parser.parse_args()
    rows = collect(args.results, args.cases, args.seeds)
    stats = {k: sum(r[k] for r in rows) for k in ('success','seen','grasp','lift','carry','release','steps')}
    stats.update(episodes=len(rows), median_steps=median(r['steps'] for r in rows),
                 success_pct=round(100 * stats['success'] / len(rows), 2),
                 steps_per_env_second=round(stats['steps'] / sum(r['seconds'] for r in rows), 2),
                 final_stages=Counter(r['final'] for r in rows))
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
