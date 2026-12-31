"""Kettle geometry and execution tests using synthetic public observations."""
import json

import numpy as np
import pytest

from casahl import kettle


def scene(angle, x=.45, y=.04, table=.22, radius=.072, height=.043, paddle=True):
    def grid(*axes):
        return np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)

    support = grid(np.linspace(.14, .80, 60), np.linspace(-.5, .5, 90), table)
    center = np.array([x, y, table])
    theta, h = np.meshgrid(np.linspace(.55 * np.pi, 1.45 * np.pi, 48), np.linspace(.01, .21, 45))
    rim = np.stack([radius * np.cos(theta), radius * np.sin(theta), h], axis=-1)
    axis = np.array([np.cos(angle), np.sin(angle), 0.])
    basis = np.stack((axis, [-axis[1], axis[0], 0.], [0., 0., 1.]))
    handle = grid(radius + .052, np.linspace(-.012, .012, 8), np.linspace(.10, .205, 30))
    bridge = grid(np.linspace(0., radius + .052, 40), 0., .205)
    lid = grid(np.linspace(-radius, 0., 15), 0., .205)
    pieces = [support, rim.reshape(-1, 3) + center, handle @ basis + center,
              bridge @ basis + center, lid + center]
    if paddle:
        switch = grid(np.linspace(radius, radius + .042, 12), np.linspace(-.009, .009, 5), height)
        pieces.append(switch @ basis + center)
    return np.vstack(pieces), center + (radius + .042) * axis + [0., 0., height]


def observation():
    return dict(command='Press down the lever to turn on the electric kettle.',
                depth=np.zeros((3, 256, 256)),
                state16=np.array([1., 2., .7, 0., 0., 0., 1., .24, .0, .61,
                                  1., .0, .0, .0, .02, -.02]))


@pytest.mark.parametrize('angle,radius,height', [(-1.8, .061, .035), (-2.6, .070, .062), (1.3, .078, .048)])
def test_switch_can_rotate_and_change_size(angle, radius, height):
    points, tip = scene(angle, x=.37, y=-.08, table=.18, radius=radius, height=height)
    switch = kettle.observe_switch(points)
    np.testing.assert_allclose(switch.tip, tip, atol=.003)
    np.testing.assert_allclose(switch.radial, [np.cos(angle), np.sin(angle)], atol=.02)
    assert abs(switch.radius - radius) < .002


def test_missing_switch_or_irrelevant_command():
    assert kettle.supports('Turn the kettle on.')
    assert not kettle.supports('Turn the kettle off.')
    assert not kettle.supports('Press down on the coffee machine lever.')
    assert kettle.observe_switch(scene(-1.7, paddle=False)[0]) is None
    for change in ({'command': 'Open the cupboard'}, {'depth': None}, {}):
        policy = kettle.KettlePolicy()
        action = policy.act({**observation(), **change})
        assert policy.stage == kettle.Phase.FAILED
        np.testing.assert_array_equal(action[0, :6], 0.)
        np.testing.assert_array_equal(action[0, 7:11], 0.)


@pytest.mark.parametrize('angle,inward', [(-2.3, 0.), (1.8, 45.), (-2., 90.)])
def test_feedback_tracks_world_target_and_entry(monkeypatch, angle, inward):
    points, tip = scene(angle)
    monkeypatch.setattr(kettle, 'cloud', lambda _: points)
    obs = observation()
    state = obs['state16']
    policy = kettle.KettlePolicy(inset=0., inward=inward)
    phases = set()
    for _ in range(160):
        action = policy.act(obs)
        diag = policy.diagnostics()
        json.dumps(diag, allow_nan=False)
        phases.add(policy.stage)
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1.
        np.testing.assert_allclose(state[:3] + diag['target_base'], [1., 2., .7] + tip, atol=.003)
        cosine = np.dot(diag['entry'], [np.cos(angle), np.sin(angle), 0.])
        assert abs(cosine + np.sin(np.deg2rad(inward))) < .02
        if diag['stage_before'] == 'press':
            assert diag['goal_position_base'][2] < diag['target_base'][2]
        state[:2] += action[0, 7:9] * .05
        state[7:10] += action[0, :3] * .05
        if policy.stage in (kettle.Phase.DONE, kettle.Phase.FAILED):
            break
    assert {kettle.Phase.ALIGN, kettle.Phase.CLEAR, kettle.Phase.LOWER, kettle.Phase.INSERT,
            kettle.Phase.PRESS, kettle.Phase.RETRACT, kettle.Phase.DONE} <= phases
    policy.reset()
    assert policy.target_world is None and policy.error is None and policy.diagnostics() == {}


def test_stuck_arm_never_presses(monkeypatch):
    points, _ = scene(-1.7)
    monkeypatch.setattr(kettle, 'cloud', lambda _: points)
    policy = kettle.KettlePolicy()
    for _ in range(145):
        policy.act(observation())
        assert policy.stage != kettle.Phase.PRESS
    assert policy.error == 'stage_timeout'
