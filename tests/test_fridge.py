"""Depth geometry and base-relative feedback for single and double doors."""
import json
import numpy as np
import pytest

from casahl import fridge


def kitchen(sides):
    def surface(x, y, z):
        return np.stack(np.meshgrid(x, y, z), axis=-1).reshape(-1, 3)
    drawer = surface(.62, np.linspace(-.40, .40, 43), np.linspace(-.34, -.08, 27))
    walls = [surface(np.linspace(.22, .62, 40), s*.43, np.linspace(.25, .55, 40)) for s in sides]
    return np.vstack([drawer, *walls])


def test_missing_door_and_wrong_instructions():
    assert fridge.supports('Close the fridge doors.')
    assert fridge.supports('shut the refrigerator.')
    assert not fridge.supports('open the fridge door.')
    assert not fridge.supports('close the blender lid')
    assert not fridge.panels(kitchen([]))
    assert not fridge.panels(np.zeros((2, 256, 256, 3)))


@pytest.mark.parametrize('sides', [(1,), (-1,), (1, -1)])
def test_geometry_and_base_sweep(monkeypatch, sides):
    pts = kitchen(sides)
    doors = fridge.panels(pts)
    np.testing.assert_allclose([d.side_y for d in doors], np.array(sides)*.43)
    np.testing.assert_allclose([d.radius for d in doors], .4, atol=.02)
    monkeypatch.setattr(fridge, 'cloud', lambda depth: pts)
    state = np.array([1., 2., .7, 0., 0., 1., 0., .25, 0., .6, 1., 0., 0., 0., .02, -.02])
    policy = fridge.FridgePolicy()
    obs = dict(command='close the fridge doors', depth=True, state16=state)
    route = []
    for _ in range(900):
        action = policy.act(obs)
        json.dumps(policy.diagnostics(), allow_nan=False)
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1
        state[7:10] += action[0, :3]*.05
        # Body x and y axes both point opposite to their world axes.
        state[:2] -= action[0, 7:9]*.045
        if not route or route[-1] != policy.stage.value:
            route.append(policy.stage.value)
        if policy.stage in (fridge.Phase.FAILED, fridge.Phase.DONE):
            break
    assert route == ['back', 'outside', 'engage', 'sweep', 'push']*len(sides) + ['done']
    policy.reset()
    assert not policy.diagnostics() and policy.origin is None


def test_stops_on_missing_depth():
    policy = fridge.FridgePolicy()
    state = np.array([0., 0., .7, 0., 0., 0., 1., .25, 0., .6, 1., 0., 0., 0., .02, -.02])
    action = policy.act(dict(command='Close the fridge door', state16=state))
    assert policy.stage == fridge.Phase.FAILED
    np.testing.assert_array_equal(action[0, 7:11], 0)
