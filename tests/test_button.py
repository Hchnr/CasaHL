"""Geometry and closed-loop tests for depth-guided appliance buttons."""
import json

import numpy as np
import pytest

from casahl import button


def scene(front=.30, edge=-.39, bottom=.42, span=.18):
    # The pull and keypad are separate pieces on an otherwise flat face.
    xyz = np.zeros((2, 150, 200, 3), dtype=np.float32)
    z, y = np.mgrid[0:100, 0:125]
    patch = xyz[1, 20:120, 25:150]
    patch[:] = np.stack([np.full_like(y, front, dtype=float),
                         edge + (124 - y) * .004, bottom + (99 - z) * .004], axis=2)
    handle = np.abs(patch[:, :, 1] - edge - span) < .018
    patch[handle & (z >= 15) & (z <= 85), 0] -= .042
    return xyz


def observation():
    return dict(state16=np.array([1., 2., .70, 0., 0., 0., 1., .24, .0, .61,
                                  1., .0, .0, .0, .02, -.02]),
                command='Press the start button on the microwave.', depth=np.zeros((3, 256, 256)))


@pytest.mark.parametrize('front,edge,bottom,span', [(.30, -.39, .42, .18), (.46, -.53, .72, .21)])
def test_panel_relative_to_visible_edge_and_pull(front, edge, bottom, span):
    panel = button.observe_panel(scene(front, edge, bottom, span))
    np.testing.assert_allclose(panel.corner, [front, edge, bottom], atol=.005)
    assert abs(panel.span - span) < .025
    assert panel.marker is None


def test_point_to_opposite_key_in_recognized_row():
    xyz = scene()
    rgb = np.zeros((3, 150, 200, 3), dtype=np.uint8)
    # Move the red stop marker between both sides of the row.
    for x in (121, 139):
        rgb[2, 94:97, x:x+2, 0] = 255
        panel = button.observe_panel(xyz, rgb)
        target = next(button.ButtonPolicy()._targets(panel))
        assert panel.marker is not None
        assert abs(target[2] - (panel.corner[2] + panel.marker[2])) < .001
        assert (target[1] - panel.corner[1] - panel.marker[1] > 0) == (x == 139)
        rgb[:] = 0


def test_visible_start_overrides_default_column_and_row():
    xyz = scene()
    rgb = np.zeros((3, 150, 200, 3), dtype=np.uint8)
    rgb[2, 98:101, 118:121, 2] = 120
    panel = button.observe_panel(xyz, rgb)
    target = next(button.ButtonPolicy()._targets(panel))
    np.testing.assert_allclose(target, xyz[1, 99, 119], atol=.005)
    assert panel.marker is None


def test_panel_at_search_boundary_cannot_supply_an_edge():
    assert button.observe_panel(scene(edge=-.65)) is None


def test_reject_unrelated_commands_missing_depth_or_unsupported_face():
    assert button.supports('Turn on the microwave')
    assert not button.supports('Press the stop button on the microwave')
    assert not button.supports('Turn off the microwave.')
    assert not button.supports('Press the start button on the oven.')
    xyz = scene()
    xyz[1, 20:120, 25:150, 0] = .30
    assert button.observe_panel(xyz) is None
    for change in ({'command': 'Open the microwave door'}, {'depth': None}, {}):
        policy = button.ButtonPolicy()
        action = policy.act({**observation(), **change})
        np.testing.assert_array_equal(action[0, :6], 0.)
        np.testing.assert_array_equal(action[0, 7:11], 0.)
        assert policy.stage == button.Phase.FAILED


def test_retract_between_taps_after_measured_contact(monkeypatch):
    monkeypatch.setattr(button, 'cloud', lambda _: scene(bottom=.64))
    policy = button.ButtonPolicy()
    obs = observation()
    state = obs['state16']
    attempts = set()
    phases = set()
    for _ in range(250):
        a = policy.act(obs)
        assert a.shape == (1, 12) and np.max(np.abs(a)) <= 1.
        d = policy.diagnostics()
        json.dumps(d, allow_nan=False)
        assert abs(d['button_base'][0] + state[0] - 1.30) < .005
        phases.add(policy.stage)
        if policy.stage == button.Phase.PRESS:
            attempts.add(policy.attempt)
            assert abs(state[2] + state[9] - policy.targets[policy.attempt][2]) < .02
        state[:2] += a[0, 7:9] * .05
        state[2] += a[0, 10] * .02
        state[7:10] += a[0, :3] * .05
        # Simulate a fingertip stopped just before the appliance plane.
        state[7] = min(state[7], 1.30 - state[0] - .01)
        if policy.stage in (button.Phase.DONE, button.Phase.FAILED):
            break
    assert len(attempts) >= 2
    assert {button.Phase.ALIGN, button.Phase.APPROACH, button.Phase.PRESS,
            button.Phase.RETRACT, button.Phase.DONE} <= phases
    policy.reset()
    assert policy.diagnostics() == {} and policy.targets == [] and policy.error is None


def test_unreachable_panel_does_not_trigger_a_press(monkeypatch):
    monkeypatch.setattr(button, 'cloud', lambda _: scene())
    policy = button.ButtonPolicy()
    for _ in range(130):
        policy.act(observation())
        assert policy.stage != button.Phase.PRESS
    assert policy.error == 'stage_timeout'


def test_detect_contact_when_base_rolls_back_under_pressure():
    policy = button.ButtonPolicy()
    obs = observation()
    state = obs['state16']
    policy.targets = [state[:3] + state[7:10] + [.012, 0., 0.]]
    policy._enter(button.Phase.PRESS)
    for _ in range(6):
        state[0] -= .003
        state[7] += .003
        policy.act(obs)
    assert policy.stage == button.Phase.RETRACT
    assert policy.diagnostics()['stalled']
