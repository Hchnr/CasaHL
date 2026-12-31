import json

import cv2
import numpy as np
import pytest

from casahl.geometry import quaternion_matrix
from casahl.stove import Phase, StovePolicy, observe_knob, supports


def stove(top, active, angle):
    """A vertical panel or a flat hob carrying narrow raised ridges."""
    y, z = np.meshgrid(np.linspace(-.3, .3, 110), np.linspace(.09, .17, 50))
    points = []
    if not top:
        points.append(np.stack([np.full_like(z, .21), y, z], axis=-1).reshape(-1, 3))
    u, v, d = np.meshgrid(np.linspace(-.016, .016, 11), np.linspace(-.005, .005, 5),
                          np.linspace(0., .011, 5))
    for index, side in enumerate([-.23, -.12, .12, .23]):
        a = angle if index == active else 0.
        vertical = np.cos(a) * u - np.sin(a) * v
        lateral = side - np.sin(a) * u - np.cos(a) * v
        if top:
            knob = np.stack([.265 + vertical, lateral, .245 - d], axis=-1)
        else:
            knob = np.stack([.175 + d, lateral, .145 + vertical], axis=-1)
        points.append(knob.reshape(-1, 3))
    return np.vstack(points)


@pytest.mark.parametrize('top', [True, False])
@pytest.mark.parametrize('side,index,tilt', [('front left', 3, -.65), ('rear right', 1, .82)])
def test_detect_tilted_ridge(top, side, index, tilt):
    command = f'Turn off the {side} burner of the stove.'
    knob = observe_knob(stove(top, index, tilt), command)
    assert knob is not None and knob.top == top
    lateral = .23 if index == 3 else -.12
    tip = [.265, lateral, .245] if top else [.175, lateral, .145]
    np.testing.assert_allclose(knob.tip, tip, atol=.001)
    assert knob.angle == pytest.approx(tilt, abs=.02)
    np.testing.assert_allclose(knob.frame.T @ knob.frame, np.eye(3))
    assert np.linalg.det(knob.frame) == pytest.approx(1.)


def test_raised_back_panel():
    points = stove(False, 3, .81) + [.56, 0., .29]
    knob = observe_knob(points, 'Turn off the front left burner of the stove.')
    np.testing.assert_allclose(knob.tip, [.735, .23, .435], atol=.001)
    assert not knob.top and knob.angle == pytest.approx(.81, abs=.02)


def test_no_panel_or_unsupported_command():
    assert not supports('Turn on the front right burner of the stove.')
    assert not supports('Turn off the sink faucet.')
    assert supports('Turn off the rear left burner of the stove.')
    assert observe_knob(np.zeros((12, 3)), 'Turn off the stove.') is None
    policy = StovePolicy()
    state = np.array([0., 0., .7, 0., 0., 0., 1., .25, 0., .59, 1., 0., 0., 0., .025, -.025])
    policy.act(dict(state16=state, command='Turn off the stove.'))
    assert policy.error == 'missing_stove_instruction_or_depth'
    assert policy.stage == Phase.FAILED


@pytest.mark.parametrize('top,angle', [(True, .8), (False, -.7), (False, .8)])
def test_approach_pinch_then_turn(monkeypatch, top, angle):
    monkeypatch.setattr('casahl.stove.cloud', lambda depth: stove(top, 1, angle))
    policy = StovePolicy()
    state = np.array([0., 0., .7, 0., 0., 0., 1., .25, 0., .59, 1., 0., 0., 0., .025, -.025])
    obs = dict(command='Turn off the rear right burner of the stove.', state16=state,
               depth=np.ones((3, 256, 256)))
    stages = set()
    turns = []
    for _ in range(250):
        action = policy.act(obs)
        stages.add(policy.stage)
        diag = policy.diagnostics()
        json.dumps(diag, allow_nan=False)
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1.
        state[:2] += action[0, 7:9] * .035
        state[7:10] += action[0, :3] * .05
        delta = cv2.Rodrigues(action[0, 3:6] * .5)[0]
        vec = cv2.Rodrigues(delta @ quaternion_matrix(state[10:14]))[0].ravel()
        half = np.linalg.norm(vec) / 2
        state[10:14] = np.r_[vec * .5 * np.sinc(half / np.pi), np.cos(half)]
        if diag.get('target_turn'):
            turns.append(diag['target_turn'])
            assert action[0, 6] == 1.
        if policy.stage == Phase.DONE:
            break
    else:
        pytest.fail('did not complete the turn')
    assert len(turns) > 2 and np.min(np.diff(turns)) >= 0
    assert diag['roll'] >= -angle % np.pi
    assert {Phase.ALIGN, Phase.APPROACH, Phase.INSERT, Phase.GRIP, Phase.TURN} <= stages
    policy.reset()
    assert policy.stage == Phase.OBSERVE and policy.knob is None and not policy.turn
