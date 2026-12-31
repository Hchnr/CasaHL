import importlib.util
import json
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[1] / 'scripts' / 'progress.py'
spec = importlib.util.spec_from_file_location('progress', script)
progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)


def episode(root, seed, node=0, policy='a' * 64):
    directory = root / f'node{node}' / f'seed{seed}'
    directory.mkdir(parents=True)
    rows = []
    for step, stage in enumerate(('grasp', 'grasp', 'lift', 'retract', 'release'), 1):
        diagnostics = {'perception': 'updated', 'object_position_base': [0, 0, 0],
                       'target_position_base': [0, 0, 1]} if step == 1 else {}
        rows.append(dict(step=step, stage=stage, diagnostics=diagnostics, success=step == 5,
                         elapsed=step / 2, action=[0] * 6 + [-1 if step == 5 else 1] + [0] * 5))
    trace = directory / 'trace.jsonl'
    trace.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    result = dict(step=5, stage='release', success=True, elapsed=2.5)
    if policy:
        result.update(seed=seed, split='target', max_steps=750, policy_sha256=policy)
        (directory / 'summary.json').write_text(json.dumps(result))
    else:
        directory.with_suffix('.log').write_text('startup\n' + repr(result) + '\n')
    return trace


def test_refresh_and_repeated_stages_count_once_and_append(tmp_path):
    episode(tmp_path, 20)
    stats = progress.summarize(progress.collect(tmp_path, seeds=(20, 20)))
    assert all(stats[k] == 1 for k in ('seen', 'grasp', 'lift', 'carry', 'release', 'success'))
    assert stats['median_steps'] == 5 and stats['steps_per_env_second'] == 2
    assert stats['wilson_95'][0] < 1
    doc = tmp_path / 'progress.md'
    doc.write_text('| date | round |\n<!-- progress-rows-end -->\nkeep me\n')
    progress.append_row(doc, stats, 'dev01', '开发', 'first')
    after = doc.read_text()
    assert '| dev01 | 开发 | 1/1 | **100.00%**' in after
    assert after.endswith('<!-- progress-rows-end -->\nkeep me\n')
    with pytest.raises(ValueError, match='duplicate'):
        progress.append_row(doc, stats, 'dev01', '开发', 'second')
    assert doc.read_text() == after


def test_incomplete_or_repeated_seed_cannot_update_table(tmp_path):
    episode(tmp_path, 20)
    doc = tmp_path / 'progress.md'
    original = 'table\n<!-- progress-rows-end -->\n'
    doc.write_text(original)
    with pytest.raises(ValueError, match='missing'):
        progress.main([str(tmp_path), '--seeds', '20', '21', '--run', 'dev', '--group', 'test',
                       '--note', 'note', '--append', str(doc)])
    assert doc.read_text() == original
    episode(tmp_path, 20, node=1)
    with pytest.raises(ValueError, match='duplicate'):
        progress.collect(tmp_path, seeds=(20, 20))


def test_reject_mixed_policies(tmp_path):
    episode(tmp_path, 20)
    episode(tmp_path, 21, policy='b' * 64)
    with pytest.raises(ValueError, match='mixed'):
        progress.collect(tmp_path, seeds=(20, 21))


@pytest.mark.parametrize('policy', [None, 'a' * 64])
def test_truncated_trace_disagrees_with_native_exit(tmp_path, policy):
    trace = episode(tmp_path, 20, policy=policy)
    assert progress.measurements(trace)['success']
    trace.write_text('\n'.join(trace.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match='disagrees'):
        progress.measurements(trace)


def test_frozen_trace_is_zero_based_and_must_match_summary(tmp_path):
    trace = tmp_path / 'trace.jsonl'
    row = dict(step=0, diagnostics={}, action=[0] * 12, stage='failed')
    trace.write_text(json.dumps(row))
    summary = dict(policy_sha256='a' * 64, success=False, steps=1, elapsed_seconds=1)
    assert not progress.measurements(trace, summary)['success']
    with pytest.raises(ValueError, match='incomplete'):
        progress.measurements(trace, dict(summary, steps=2))
    trace.write_text(json.dumps(dict(row, step=1)))
    with pytest.raises(ValueError, match='non-consecutive'):
        progress.measurements(trace, summary)
