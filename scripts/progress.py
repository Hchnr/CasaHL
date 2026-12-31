"""Validate complete frozen or native runs and optionally append one progress row."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from casahl.batch_eval import DEVELOPMENT_CASES
from casahl.evaluation import wilson_interval
from casahl.score import score
from casahl.target50 import load_cases


def native_summary(trace):
    path = trace.with_name('summary.json')
    if path.is_file():
        result = json.loads(path.read_text())
        if trace.parent.name != f"seed{result['seed']}":
            raise ValueError(f'wrong development seed in {path}')
        return result
    # The first development runs logged a final Python dict after the step loop.
    log = trace.parent.with_suffix('.log').read_text().splitlines()
    if not log or not log[-1].startswith('{'):
        raise ValueError(f'no normal development exit for {trace}')
    return ast.literal_eval(log[-1])


def measurements(trace, summary=None):
    stages = set()
    seen, released, count = False, False, 0
    with trace.open() as source:
        for row in map(json.loads, source):
            if row['step'] != count + int(summary is None):
                raise ValueError(f'non-consecutive steps in {trace}')
            count += 1
            stages.add(row['stage'])
            d = row['diagnostics']
            # The first detection and a scheduled refresh can share one tick.
            seen |= d.get('perception') == 'accepted' or (
                d.get('object_position_base') is not None and d.get('target_position_base') is not None)
            released |= 'lift' in stages and row['action'][6] < 0 and row['stage'] != 'failed'
    if not count or (summary is not None and count != summary['steps']):
        raise ValueError(f'incomplete trace in {trace}')
    if summary is None:
        record = native_summary(trace)
        if any(record[k] != row[k] for k in ('step', 'success', 'stage', 'elapsed')):
            raise ValueError(f'development summary disagrees with {trace}')
        success, seconds = row['success'], row['elapsed']
        identity = tuple(record.get(k) for k in ('policy_sha256', 'split', 'max_steps',
                                                 'task', 'observation_mode', 'full_horizon',
                                                 'protocol', 'protocol_sha256'))
    else:
        success, seconds = summary['success'], summary['elapsed_seconds']
        identity = (summary['policy_sha256'],)
    if type(success) is not bool or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f'invalid success or duration for {trace}')
    return dict(success=success, seen=seen, grasp='grasp' in stages, lift='lift' in stages,
                carry=bool(stages & {'retract', 'transport'}), release=released,
                steps=count, seconds=seconds, final=row['stage'], identity=identity)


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
    expected = {f'seed{i}' for i in range(seeds[0], seeds[1] + 1)}
    if not expected or len(traces) != len(expected) or {t.parent.name for t in traces} != expected:
        raise ValueError('missing, extra or duplicate development seeds')
    rows = [measurements(t) for t in traces]
    if len({r['identity'] for r in rows}) != 1:
        raise ValueError('mixed development policies, splits or step limits')
    return rows


def summarize(rows):
    stats = {k: sum(r[k] for r in rows) for k in ('success', 'seen', 'grasp', 'lift', 'carry', 'release', 'steps')}
    stats.update(episodes=len(rows), median_steps=median(r['steps'] for r in rows),
                 success_pct=round(100 * stats['success'] / len(rows), 2),
                 wilson_95=wilson_interval(stats['success'], len(rows)),
                 steps_per_env_second=round(stats['steps'] / sum(r['seconds'] for r in rows), 2),
                 final_stages=Counter(r['final'] for r in rows),
                 policy_sha256=rows[0]['identity'][0])
    return stats


def append_row(path, stats, run, group, note):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', run) or any(c in group + note for c in '|\n\r'):
        raise ValueError('invalid run name or Markdown table cell')
    text = path.read_text()
    marker = '\n<!-- progress-rows-end -->'
    if text.count(marker) != 1:
        raise ValueError('expected a single progress table marker')
    before, after = text.split(marker)
    if any(line.split('|')[2].strip() == run for line in before.splitlines() if line.startswith('| ')):
        raise ValueError(f'duplicate progress run: {run}')
    day = datetime.now(timezone.utc).date().isoformat()
    low, high = stats['wilson_95']
    policy = stats['policy_sha256']
    cells = [day, run, group, f"{stats['success']}/{stats['episodes']}", f"**{stats['success_pct']:.2f}%**",
             f'{100*low:.1f}–{100*high:.1f}', *(str(stats[k]) for k in ('seen', 'grasp', 'lift', 'carry', 'release')),
             f"{stats['median_steps']:g}", f"{stats['steps_per_env_second']:.2f}",
             f"`{policy[:8]}`" if policy else '—', note]
    path.write_text(before + '\n| ' + ' | '.join(cells) + ' |' + marker + after)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--cases', type=Path)
    source.add_argument('--seeds', type=int, nargs=2, metavar=('FIRST', 'LAST'))
    parser.add_argument('--append', type=Path, help='append a completed row to docs/progress.md')
    parser.add_argument('--run', help='unique round name')
    parser.add_argument('--group', help='native development cohort name')
    parser.add_argument('--note', help='change or observation for this round')
    args = parser.parse_args(argv)
    if args.append and not (args.run and args.note and (args.cases or args.group)):
        parser.error('--append requires --run, --note and a --group for native runs')
    stats = summarize(collect(args.results, args.cases, args.seeds))
    if args.append:
        append_row(args.append, stats, args.run, '**冻结**' if args.cases else args.group, args.note)
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
