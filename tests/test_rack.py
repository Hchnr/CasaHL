import json

import numpy as np
import pytest

from casahl.drawer import Phase
from casahl.rack import DoorPhase, RackPolicy, front_edge, observe_rack, supports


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


def test_front_edge_prefers_panel_in_front_of_wire_grid():
    points = shelf()
    panel = points[points[:, 2] > -.25].copy()
    panel[:, 0] = .14
    panel[:, 2] = -.04
    edge = front_edge(np.vstack((points, panel)), .45)
    np.testing.assert_allclose(edge[:2], [.14, .45], atol=.005)
    assert front_edge(points, -.45) is None


@pytest.mark.parametrize('direction', ['in', 'out'])
def test_opposite_rack_motion_and_reset(monkeypatch, direction):
    policy = RackPolicy()
    state = np.array([0., 0., .7, 0., 0., 0., 1., .25, 0., .59, 1., 0., 0., 0., .025, -.025])
    monkeypatch.setattr('casahl.rack.cloud', lambda depth: shelf() - [*state[:2], 0.])
    obs = dict(command=f'Fully slide the top dishwasher rack {direction}.',
               depth=np.ones((3, 256, 256)), state16=state)
    moved = False
    stages = set()
    for _ in range(260):
        action = policy.act(obs)
        stages.add(policy.stage)
        json.dumps(policy.diagnostics(), allow_nan=False)
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1.
        state[:2] += action[0, 7:9] * .035
        state[7:10] += action[0, :3] * .05
        if policy.stage in (Phase.INSERT, Phase.PULL) and action[0, 7]:
            assert action[0, 7] * (1 if direction == 'in' else -1) > 0
            moved = True
        if policy.stage in (Phase.DONE, Phase.FAILED):
            break
    assert policy.stage == Phase.DONE and moved
    assert {DoorPhase.BACK, DoorPhase.MOVE, DoorPhase.TOUCH, DoorPhase.PRESS, DoorPhase.CLEAR} <= stages
    policy.reset()
    assert policy.stage == Phase.OBSERVE and policy.outward is None
