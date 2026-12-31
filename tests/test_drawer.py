import json

import numpy as np
import pytest

from casahl.drawer import DrawerPolicy, Phase, find_pull, supports


def facade(handles=True):
    y, z = np.meshgrid(np.arange(-.62, .62, .006), np.arange(-.1, .15, .006))
    x = np.full_like(z, .32)
    if handles:
        x[(np.abs(z - .08) < .01) & (np.abs(np.abs(y) - .37) < .08)] -= .03
    # A vertical handle should not be selected.
    x[(np.abs(y - .20) < .01) & (np.abs(z - .08) < .06)] -= .03
    return np.stack((x, y, z), axis=-1)


def test_select_horizontal_pull_by_language():
    points = facade()
    for side, sign in [('left', 1), ('right', -1)]:
        goal = find_pull(points, f'Open the {side} drawer.')
        np.testing.assert_allclose(goal, [.29, sign * .37, .08], atol=.005)
    assert find_pull(facade(False), 'Open the drawer.') is None
    assert find_pull(np.zeros((2, 3, 3)), 'Open the drawer.') is None
    assert supports('Pull the drawer open.')
    assert not supports('Close the drawer.')
    assert not supports('Open the cabinet.')


def test_select_knob_but_ignore_vertical_edge():
    points = facade(False)
    knob = np.hypot(points[:, :, 1] + .32, points[:, :, 2] - .07) < .015
    points[knob, 0] -= .034
    np.testing.assert_allclose(find_pull(points, 'Open right drawer.'), [.286, -.32, .07], atol=.004)
    assert find_pull(points, 'Open left drawer.') is None


def observation():
    state = np.array([0, 0, .7, 0, 0, 0, 1, .25, 0, .59, 1, 0, 0, 0, .02, -.02], dtype=float)
    return {'state16': state, 'depth': None, 'command': 'Open the left drawer.'}


@pytest.mark.parametrize('roll', [-1, 1])
def test_reach_and_pull_from_observed_displacement(monkeypatch, roll):
    agent = DrawerPolicy(roll=roll, tilt=.2)
    obs = observation()
    state = obs['state16']
    agent.act(obs)
    assert agent.stage == Phase.FAILED
    agent.reset()
    assert agent.error is None
    obs['depth'] = np.ones((3, 256, 256))
    monkeypatch.setattr('casahl.drawer.cloud', lambda depth: facade())
    rotation = agent.controller.desired_rotation
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(rotation), 1.)
    stages = set()
    for _ in range(260):
        action = agent.act(obs)
        assert action.shape == (1, 12)
        assert np.max(np.abs(action)) <= 1
        json.dumps(agent.diagnostics(), allow_nan=False)
        state[:2] += action[0, 7:9] * .035
        state[7:10] += action[0, :3] * .05
        if agent.stage == Phase.PULL:
            assert action[0, 6] == 1 and action[0, 7] < 0
        stages.add(agent.stage)
        if agent.stage in (Phase.DONE, Phase.FAILED):
            break
    assert agent.stage == Phase.DONE
    assert {Phase.ALIGN, Phase.APPROACH, Phase.INSERT, Phase.GRIP, Phase.PULL} <= stages


def test_failed_approach_stops(monkeypatch):
    agent = DrawerPolicy()
    obs = observation()
    obs['depth'] = np.ones((3, 256, 256))
    monkeypatch.setattr('casahl.drawer.cloud', lambda depth: facade())
    for _ in range(101):
        agent.act(obs)
    assert agent.stage == Phase.FAILED and agent.error == 'stage_timeout'
    action = agent.act(obs)
    assert np.all(action[0, :6] == 0) and np.all(action[0, 7:11] == 0)


def test_blocked_base_retracts_loaded_arm():
    policy = DrawerPolicy()
    obs = observation()
    state = obs['state16']
    state[7:10] = [.63, -.1, .075]
    policy.start = state[7:10].copy()
    policy.pull_world = np.array([.7, -.1, .775])
    policy._enter(Phase.PULL)
    for _ in range(8):
        assert policy.act(obs)[0, 0] == 0.
    assert policy.act(obs)[0, 0] < 0
    assert policy.diagnostics()['arm_retreat'] > 0
    policy.reset()
    assert not policy.base_track and not policy.retreat


def test_insertion_blocked_below_target_retries_once():
    policy = DrawerPolicy()
    obs = observation()
    state = obs['state16']
    state[7:10] = [.61, -.1, .05]
    policy.pull_world = np.array([.62, -.1, .77])
    policy._enter(Phase.INSERT)
    for _ in range(8):
        policy.act(obs)
    assert policy.stage == Phase.APPROACH and policy.bias > 0
    policy._enter(Phase.INSERT)
    for _ in range(8):
        policy.act(obs)
    assert policy.stage == Phase.INSERT
