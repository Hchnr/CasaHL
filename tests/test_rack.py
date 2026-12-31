import json

import numpy as np
import pytest

from casahl.rack import Phase, RackPolicy, observe_rack, supports


def shelf(side=1):
    x, y = np.meshgrid(np.linspace(.41, .71, 20), np.linspace(-.21, .21, 50))
    bottom = np.stack([x, y + side * .45, np.full_like(y, -.59)], axis=-1)
    x, y = np.meshgrid(np.linspace(.18, .42, 14), np.linspace(-.21, .21, 40))
    wires = np.stack([x, y + side * .45, np.full_like(y, -.07)], axis=-1)
    return np.vstack([bottom.reshape(-1, 3), wires.reshape(-1, 3)])


def test_rack_rim_uses_side_of_lower_plane():
    for side in (-1, 1):
        rim = observe_rack(shelf(side))
        np.testing.assert_allclose(rim, [.18, side * .45, -.07], atol=.008)
    assert observe_rack(np.zeros((20, 30, 3))) is None
    assert supports('Fully slide the top dishwasher rack in.')
    assert not supports('Open the dishwasher.')


def test_discard_sloping_panel_in_front_of_wire_grid():
    points = shelf()
    panel = points[points[:, 2] > -.25].copy()
    panel[:, 0] = .10
    panel[:, 2] = -.04
    edge = observe_rack(np.vstack((points, panel)))
    np.testing.assert_allclose(edge[:2], [.18, .45], atol=.005)


@pytest.mark.parametrize('direction', ['in', 'out'])
def test_opposite_rack_motion_and_reset(monkeypatch, direction):
    policy = RackPolicy()
    state = np.array([0., 0., .7, 0., 0., 0., 1., .25, 0., .59, 1., 0., 0., 0., .025, -.025])
    monkeypatch.setattr('casahl.rack.cloud', lambda depth: shelf() - [*state[:2], 0.])
    obs = dict(command=f'Fully slide the top dishwasher rack {direction}.',
               depth=np.ones((3, 256, 256)), state16=state)
    moved = False
    stages = set()
    goals = {}
    for _ in range(260):
        action = policy.act(obs)
        stages.add(policy.stage)
        diag = policy.diagnostics()
        json.dumps(diag, allow_nan=False)
        if 'goal_position_base' in diag:
            goals[diag['stage_before']] = np.subtract(diag['goal_position_base'], diag['pull_base'])
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1.
        state[:2] += action[0, 7:9] * .035
        state[7:10] += action[0, :3] * .05
        if policy.stage == Phase.SLIDE and action[0, 7]:
            assert action[0, 7] * (1 if direction == 'in' else -1) > 0
            moved = True
        if policy.stage in (Phase.DONE, Phase.FAILED):
            break
    assert policy.stage == Phase.DONE and moved
    assert {Phase.BACK, Phase.ALIGN, Phase.APPROACH, Phase.LOWER, Phase.SLIDE} <= stages
    if direction == 'out':
        assert goals['approach'][0] < 0 < goals['extend'][0]
        assert goals['extend'][2] > 0 > goals['lower'][2]
    else:
        assert Phase.EXTEND not in stages
    policy.reset()
    assert policy.stage == Phase.OBSERVE and policy.outward is None
