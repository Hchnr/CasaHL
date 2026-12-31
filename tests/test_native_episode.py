import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

script = Path(__file__).resolve().parents[1] / 'scripts' / 'native_episode.py'
spec = importlib.util.spec_from_file_location('native_episode', script)
native_episode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native_episode)


def fake_env():
    env = Mock()
    robot = Mock()
    robot.composite_controller._action_split_indexes = {
        'right': (0, 6), 'right_gripper': (6, 7), 'base': (7, 10), 'torso': (10, 11)}
    env.robots = [robot]
    env.get_ep_meta.return_value = {'lang': 'place the object', 'hidden': 'secret'}
    obs = {c + '_image': np.arange(6).reshape(2, 1, 3) for c in native_episode.CAMERAS}
    env.reset.return_value = obs
    env.step.return_value = (obs, 1, False, {'hidden': 'secret'})
    return env


@pytest.mark.parametrize('stage,success,steps', [('lift', True, 1), ('failed', False, 1),
                                                ('done', False, 1), ('grasp', False, 2)])
def test_public_inputs_and_early_stop(tmp_path, monkeypatch, stage, success, steps):
    env = fake_env()
    env._check_success.return_value = success
    policy = Mock(error=None)
    policy.skill.stage.value = stage
    policy.act.return_value = np.zeros((1, 12))
    policy.diagnostics.return_value = {}
    monkeypatch.setattr(native_episode, 'KitchenPolicy', lambda: policy)
    result = native_episode.run_episode(tmp_path, 1, 42, 'target', 2, Mock(return_value=env),
                                        lambda obs: np.zeros(16))
    public = policy.act.call_args.args[0]
    assert set(public) == {'rgb', 'state16', 'command'}
    assert public['command'] == 'place the object'
    assert public['rgb'][0, 0, 0, 0] == 3
    folder = tmp_path / 'node1' / 'seed42'
    rows = list(map(json.loads, (folder / 'trace.jsonl').read_text().splitlines()))
    assert [r['step'] for r in rows] == list(range(1, steps + 1))
    assert result == json.loads((folder / 'summary.json').read_text())
    assert result['success'] is success and result['step'] == steps
    assert result['setup_seconds'] >= 0 and result['elapsed'] >= 0
    assert result['seed'] == 42 and result['split'] == 'target' and len(result['policy_sha256']) == 64
    env.close.assert_called_once()


def test_no_summary_on_failure(tmp_path):
    env = fake_env()
    env.reset.side_effect = RuntimeError('reset failed')
    with pytest.raises(RuntimeError, match='reset failed'):
        native_episode.run_episode(tmp_path, 0, 5, 'pretrain', 1, Mock(return_value=env), Mock())
    env.close.assert_called_once()
    assert not (tmp_path / 'node0' / 'seed5' / 'summary.json').exists()


def test_full_horizon_continues_after_policy_reports_failure(tmp_path, monkeypatch):
    env = fake_env()
    env._check_success.return_value = False
    policy = Mock(error='failed')
    policy.skill.stage.value = 'failed'
    policy.act.return_value = np.zeros((1, 12))
    policy.diagnostics.return_value = {}
    monkeypatch.setattr(native_episode, 'KitchenPolicy', lambda: policy)
    result = native_episode.run_episode(tmp_path, 0, 55, 'pretrain', 3, Mock(return_value=env),
                                        lambda obs: np.zeros(16), task='OpenDrawer', full_horizon=True)
    assert result['step'] == 3 and result['full_horizon']
    assert result['observation_mode'] == 'rgb' and result['task'] == 'OpenDrawer'
    assert env.step.call_count == 3


def test_native_sensor_adapter_ignores_nonpublic_observations():
    keys = ('base_pos', 'base_quat', 'base_to_eef_pos', 'base_to_eef_quat', 'gripper_qpos')
    state = np.arange(16, dtype=float)
    obs = dict(zip(('robot0_' + k for k in keys), np.split(state, [3, 7, 10, 14])))
    obs['object-state'] = np.full(100, np.nan)
    np.testing.assert_array_equal(native_episode.public_state(obs), state)
    obs['robot0_gripper_qpos'] = np.ones(3)
    with pytest.raises(ValueError):
        native_episode.public_state(obs)
