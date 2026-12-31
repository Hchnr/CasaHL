"""Synthetic geometry and feedback tests for a horizontal hinged panel."""
import json
import numpy as np
import pytest

from casahl import closing


def open_door(front=.2, center=-.05, table=.22, radius=.23):
    def plane(x, y, z):
        return np.stack(np.meshgrid(x, y, z), axis=-1).reshape(-1, 3)
    support = plane(np.linspace(.2, .7, 30), np.linspace(-.48, .48, 90), table)
    lip = plane(np.linspace(front, front + .018, 15), np.linspace(-.18, .18, 45) + center,
                table + .068)
    face = plane(front + radius, np.linspace(-.2, .2, 40) + center,
                 np.linspace(table + .20, table + .32, 30))
    return np.vstack([support, lip, face])


@pytest.mark.parametrize('front,center,table,radius', [(.15, .12, .24, .21), (.34, -.09, .18, .27)])
def test_horizontal_door_tracks_geometry(front, center, table, radius):
    door = closing.observe_door(open_door(front, center, table, radius))
    np.testing.assert_allclose(door.lip, [front, center, table + .068], atol=.003)
    assert abs(door.radius - radius) < .003
    assert abs(door.counter - table) < 1e-5
    assert abs(door.width - .36) < .02


def observation():
    return dict(state16=np.array([1., 2., .70, 0., 0., 0., 1., .24, .0, .61,
                                  1., .0, .0, .0, .02, -.02]),
                command='Close the toaster oven door.', depth=np.zeros((3, 256, 256)))


def test_missing_instruction_or_depth_stops_without_moving():
    assert not closing.supports('Open the toaster oven door')
    assert not closing.supports('Close the fridge door')
    assert closing.supports('Shut the TOASTER-oven door.')
    for change in ({'command': 'Open the door'}, {'depth': None}, {}):
        policy = closing.ClosingPolicy()
        action = policy.act({**observation(), **change})[0]
        assert policy.skill.stage.value == 'failed'
        np.testing.assert_array_equal(action[:6], 0)
        np.testing.assert_array_equal(action[7:11], 0)


def test_approach_and_scoop_follow_moving_base_and_hand(monkeypatch):
    monkeypatch.setattr(closing, 'cloud', lambda depth: open_door())
    policy = closing.ClosingPolicy()
    obs = observation()
    state = obs['state16']
    stages = set()
    for _ in range(150):
        action = policy.act(obs)
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1
        diag = policy.diagnostics()
        json.dumps(diag, allow_nan=False)
        assert abs(diag['lip_base'][0] + state[0] - 1.2) < .003
        stages.add(policy.skill.stage.value)
        state[0] += action[0, 7] * .05
        state[7:10] += action[0, :3] * .05
        if policy.stage in (closing.Phase.FAILED, closing.Phase.DONE):
            break
    assert {'back', 'align', 'lower', 'scoop', 'lift', 'push', 'done'} <= stages
    assert .38 < policy.diagnostics()['lip_base'][0] < .42
    np.testing.assert_allclose(policy.controller.desired_rotation.T @
                               policy.controller.desired_rotation, np.eye(3), atol=1e-6)
    policy.reset()
    assert policy.error is None and policy.diagnostics() == {} and policy.door is None


def test_inability_to_reach_never_advances_to_scoop(monkeypatch):
    monkeypatch.setattr(closing, 'cloud', lambda depth: open_door())
    policy = closing.ClosingPolicy()
    obs = observation()
    for _ in range(150):
        policy.act(obs)
        assert policy.stage not in {closing.Phase.SCOOP, closing.Phase.LIFT}
    assert policy.stage == closing.Phase.FAILED


def test_unrelated_raised_edges_at_sides_are_ignored():
    side = np.stack(np.meshgrid(np.linspace(.11, .12, 15), np.linspace(.29, .36, 40),
                                np.linspace(.25, .32, 6)), axis=-1).reshape(-1, 3)
    door = closing.observe_door(np.vstack([open_door(), side]))
    np.testing.assert_allclose(door.lip, [.2, -.05, .288], atol=.003)
    assert .21 < door.radius < .25


def test_recheck_lip_excludes_the_wrist_and_counter():
    pts = open_door()
    door = closing.observe_door(pts)
    assert closing.panel_still_low(pts, door.lip, door.width, door.lip)
    outside_lip = np.abs(pts[:, 2] - door.lip[2]) > .01
    hand = np.abs(pts[:, 1] - door.lip[1]) < .05
    assert not closing.panel_still_low(pts[outside_lip | hand], door.lip, door.width, door.lip)
