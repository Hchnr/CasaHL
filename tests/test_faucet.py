"""Tests for faucet geometry and feedback using synthetic public frames."""
import json

import numpy as np
import pytest

from casahl import faucet


def scene(x=.71, y=-.18, side=-1., table=.22, lever=True):
    def block(xs, ys, zs):
        return np.stack(np.meshgrid(xs, ys, zs), axis=-1).reshape(-1, 3)
    support = block(np.linspace(.12, .82, 55), np.linspace(-.6, .6, 72), table)
    post = block([x - .01, x, x + .01], [y - .01, y, y + .01],
                 np.linspace(table, table + .35, 75))
    wall = block(x + .08, np.linspace(-.50, .50, 120), np.linspace(table, table + .5, 51))
    if not lever:
        return np.vstack((support, post, wall))
    hub = block([x - .005, x, x + .005], y + side * np.linspace(0., .08, 22), table + .056)
    handle = block([x - .005, x, x + .005], y + side * .08, np.linspace(table + .056, table + .133, 25))
    return np.vstack((support, post, wall, hub, handle))


def observation():
    return dict(state16=np.array([1., 2., .70, 0., 0., 0., 1., .24, .0, .61,
                                  1., .0, .0, .0, .02, -.02]),
                command='Turn on the sink faucet.', depth=np.zeros((3, 256, 256)))


@pytest.mark.parametrize('x,y,side,table', [(.71, -.18, -1., .22), (.58, .28, 1., .19)])
def test_observe_lever_on_either_side(x, y, side, table):
    result = faucet.observe_lever(scene(x, y, side, table))
    assert result.outward == side
    np.testing.assert_allclose(result.tip, [x, y + side * .08, table + .133], atol=.01)
    np.testing.assert_allclose(result.pivot, [x, y + side * .08, table + .056], atol=.01)
    assert abs(result.table - table) < .001


def test_fail_closed_without_lever_or_command():
    assert faucet.supports('Open the sink tap')
    assert not faucet.supports('Turn the sink faucet off')
    assert faucet.observe_lever(scene(lever=False)) is None
    for change in ({'command': 'Open the fridge'}, {'depth': None}, {}):
        policy = faucet.FaucetPolicy()
        action = policy.act({**observation(), **change})
        assert policy.stage == faucet.Phase.FAILED
        np.testing.assert_array_equal(action[0, :6], 0.)
        np.testing.assert_array_equal(action[0, 7:11], 0.)


@pytest.mark.parametrize('direction,axis,sign', [('out', 1, -1), ('pull', 0, -1), ('push', 0, 1)])
def test_motion_is_relative_to_the_measured_handle(monkeypatch, direction, axis, sign):
    monkeypatch.setattr(faucet, 'cloud', lambda _: scene())
    obs = observation()
    state = obs['state16']
    policy = faucet.FaucetPolicy(direction=direction)
    phases = set()
    for _ in range(160):
        action = policy.act(obs)
        diag = policy.diagnostics()
        json.dumps(diag, allow_nan=False)
        phases.add(policy.stage)
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1.
        assert abs(state[0] + diag['tip_base'][0] - 1.71) < .005
        if diag['stage_before'] == 'move':
            assert sign * (diag['goal_position_base'][axis] - diag['tip_base'][axis]) > .02
        state[:2] += action[0, 7:9] * .05
        state[7:10] += action[0, :3] * .05
        if policy.stage in (faucet.Phase.DONE, faucet.Phase.FAILED):
            break
    assert {faucet.Phase.ALIGN, faucet.Phase.CLEAR, faucet.Phase.APPROACH, faucet.Phase.LOWER,
            faucet.Phase.MOVE, faucet.Phase.RETRACT, faucet.Phase.DONE} <= phases
    policy.reset()
    assert policy.lever is None and policy.error is None and policy.diagnostics() == {}


def test_never_sweep_without_reaching_the_lever(monkeypatch):
    monkeypatch.setattr(faucet, 'cloud', lambda _: scene())
    policy = faucet.FaucetPolicy()
    for _ in range(150):
        policy.act(observation())
        assert policy.stage != faucet.Phase.MOVE
    assert policy.error == 'stage_timeout'
