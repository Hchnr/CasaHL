"""Handle detection and arc tracking in mobile-base coordinates."""
import json

import numpy as np
import pytest

from casahl import cabinet


def kitchen(centers, height=.86):
    def surface(x, y, z):
        return np.stack(np.meshgrid(x, y, z), axis=-1).reshape(-1, 3)

    front = surface(.46, np.linspace(-.50, .50, 80), np.linspace(.25, 1.03, 50))
    bars = [surface(.425, np.linspace(y-.01, y+.01, 7),
                    np.linspace(height-.07, height+.07, 40)) for y in centers]
    return np.vstack([front, *bars])


def test_instruction_and_rejected_geometry():
    assert cabinet.supports('Open the cabinet doors.')
    assert cabinet.supports('Open the cupboard.')
    assert not cabinet.supports('Close the cabinet doors.')
    assert not cabinet.supports('Place the mug in the open cabinet.')
    assert not cabinet.handles(kitchen([]), False)
    assert not cabinet.handles(kitchen([-.1]), True)
    assert not cabinet.handles(np.zeros((2, 256, 256, 3)), False)


def test_long_handles_and_side_from_partial_opening():
    pts = kitchen([.03, -.04])
    pts[pts[:, 0] < .46, 0] -= .06
    pair = cabinet.handles(pts, True)
    np.testing.assert_allclose(np.array(pair)[:, 0], .365)
    panel = np.stack(np.meshgrid([.6], np.linspace(.12, .18, 20), np.linspace(.75, .83, 20)),
                     axis=-1).reshape(-1, 3)
    assert cabinet.opening_side(panel, [.89, 0., .65], -1) == 1
    assert cabinet.opening_side(panel, [.89, .15, .65], -1) == -1
    assert cabinet.opening_side(panel, [.60, 0., .65], -1) == -1


@pytest.mark.parametrize('centers,height', [([.24], .88), ([.12, .03], .42), ([-.04, -.12], .87)])
def test_pull_tracks_observed_handle(monkeypatch, centers, height):
    pts = kitchen(centers, height)
    bars = cabinet.handles(pts, len(centers) > 1)
    np.testing.assert_allclose(bars, [[.425, y, height] for y in centers], atol=.005)
    monkeypatch.setattr(cabinet, 'cloud', lambda depth: pts)
    state = np.array([1., 2., .7, 0., 0., 1., 0., .24, 0., .6, 1., 0., 0., 0., .02, -.02])
    policy = cabinet.CabinetPolicy()
    command = 'Open the cabinet door' + ('s' if len(centers) > 1 else '')
    obs = dict(command=command, depth=True, state16=state)
    route = []
    for _ in range(600):
        action = policy.act(obs)
        json.dumps(policy.diagnostics(), allow_nan=False)
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1
        state[7:10] += action[0, :3]*.05
        # The robot's forward direction points along world negative x.
        state[:2] -= action[0, 7:9]*.045
        state[2] = min(1.03, state[2]+.035*action[0, 10])
        state[14:16] = [.01, -.01] if action[0, 6] > 0 else [.04, -.04]
        if not route or route[-1] != policy.stage.value:
            route.append(policy.stage.value)
        if policy.stage in (cabinet.Phase.FAILED, cabinet.Phase.DONE):
            break
    steps = ['align', 'approach', 'insert', 'grip', 'pull', 'release', 'retract',
             'center', 'reach', 'sweep', 'return']
    assert route == steps*len(centers) + ['done']
    policy.reset()
    assert not policy.diagnostics() and policy.origin is None and not policy.bars


def test_stops_on_missing_depth():
    policy = cabinet.CabinetPolicy()
    state = np.array([0., 0., .7, 0., 0., 0., 1., .25, 0., .6, 1., 0., 0., 0., .02, -.02])
    action = policy.act(dict(command='Open the cabinet door', state16=state))
    assert policy.stage == cabinet.Phase.FAILED
    np.testing.assert_array_equal(action[0, 7:11], 0)


def test_stops_base_when_panel_blocks_wrist(monkeypatch):
    monkeypatch.setattr(cabinet, 'cloud', lambda depth: kitchen([-.2]))
    policy = cabinet.CabinetPolicy()
    state = np.array([0., 0., .7, 0., 0., 0., 1., .25, 0., .6, 1., 0., 0., 0., .02, -.02])
    obs = dict(command='Open the cabinet door', depth=True, state16=state)
    policy.act(obs)
    policy._enter(cabinet.Phase.SWEEP)
    state[8] = -.32
    action = policy.act(obs)
    assert policy.diagnostics()['target'][0] == pytest.approx(-.07)
    assert action[0, 8] == 0.
    assert policy.stage == cabinet.Phase.RETURN
