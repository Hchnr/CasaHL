import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from casahl.benchmark import Task

script = Path(__file__).resolve().parents[1] / 'scripts' / 'native_batch.py'
spec = importlib.util.spec_from_file_location('native_batch', script)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)

catalog = {'a': Task('atomic_seen', 300), 'b': Task('atomic_seen', 750)}


def test_partition_disjoint_with_even_task_count():
    nodes = [batch.partition(catalog, list(catalog), range(10), 2, rank) for rank in (0, 1)]
    assert not set(nodes[0]) & set(nodes[1])
    assert set(nodes[0] + nodes[1]) == {(t, seed) for t in catalog for seed in range(10)}
    for node in nodes:
        assert len(node) == 10
        assert node[0][0] == 'b'
        assert sum(t == 'a' for t, _ in node) == 5
    with pytest.raises(ValueError):
        batch.partition(catalog, ['a', 'a'], range(5), 2, 0)


def test_run_sets_per_task_horizons_and_reports_failures(tmp_path, monkeypatch, capsys):
    commands = []

    def simulate(command, **kwargs):
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == kwargs['env']['MUJOCO_EGL_DEVICE_ID']
        assert kwargs['env']['MUJOCO_GL'] == 'egl'
        commands.append(command)
        assert '--full-horizon' in command
        return SimpleNamespace(returncode=int(command[command.index('--task') + 1] == 'a'))

    monkeypatch.setattr(batch.subprocess, 'run', simulate)
    args = SimpleNamespace(output=tmp_path, dev_steps=0, rank=1, workers_per_gpu=2,
                           observation_mode='rgbd', pretrain50=None)
    failed = batch.run(args, catalog, ['2', '3'], [('a', 10), ('b', 11)])
    assert failed == [('a', 10)]
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sorted(e['exit'] for e in events) == [0, 1]
    assert all(e['node_elapsed_seconds'] >= e['wall_seconds'] >= 0 for e in events)
    assert all(e['jobs'] == 2 and e['rank'] == 1 for e in events)
    assert sorted(int(c[c.index('--max-steps') + 1]) for c in commands) == [300, 750]
    with pytest.raises(FileExistsError):
        batch.run(args, catalog, ['2'], [('a', 10)])
