import numpy as np

from casahl.plating import PlatingPolicy, find_food_and_plate, supports
from casahl.policy import Stage


def scene(shift):
    x, y = np.mgrid[.2:.72:.005, -.31:.31:.005]
    radius = np.hypot(x - .33, y - shift)
    counter = np.stack((x, y, .21 + .018 * (radius < .1)), axis=2).reshape(-1, 3)
    x, z = np.mgrid[.51:.61:.004, .42:.48:.004]
    food = np.stack((x, np.full_like(x, shift), z), axis=2).reshape(-1, 3)
    colors = np.vstack([np.full_like(counter, 150), np.tile([140, 85, 40], (len(food), 1))])
    return np.vstack([counter, food]), colors.astype('uint8')


def test_plate_and_toast_follow_observed_lateral_shift():
    for shift in (-.15, .12):
        xyz, rgb = scene(shift)
        food, plate = find_food_and_plate(xyz, rgb)
        np.testing.assert_allclose(food, [.56, shift, .48], atol=.008)
        np.testing.assert_allclose(plate, [.33, shift, .23], atol=.008)
        assert find_food_and_plate(xyz, np.zeros_like(rgb)) is None


def test_no_depth_means_no_approach():
    assert supports('Place the toasted item on a plate.')
    assert not supports('Put the mug on a plate.')
    policy = PlatingPolicy()
    command = policy.act({'state16': np.array([0, 0, 0, 0, 0, 0, 1, .4, 0, .5, 1, 0, 0, 0, 0, 0])})
    assert np.all(command[0, :6] == 0)
    assert policy.stage == Stage.FAILED
    policy.reset()
    assert policy.stage == Stage.APPROACH


def test_rim_localization_with_adjacent_appliance_and_missing_plate():
    xyz, rgb = scene(.05)
    x, y, z = xyz.T
    feet = (x > .42) & (x < .52) & (np.abs(y - .05) < .024)
    z[feet] = .228
    _, plate = find_food_and_plate(xyz, rgb)
    np.testing.assert_allclose(plate, [.33, .05, .23], atol=.016)
    z[z < .30] = .21
    assert find_food_and_plate(xyz, rgb) is None


def test_pivot_resets_and_stalled_lift_has_limited_torso_motion():
    policy = PlatingPolicy()
    rotation = policy.controller.desired_rotation.copy()
    policy.food = policy.grip = np.array([.50, 0., .49])
    policy.plate = np.array([.28, .02, .22])
    policy._enter(Stage.LIFT)
    state = np.array([0, 0, 0, 0, 0, 0, 1, .5, 0, .49, 1, 0, 0, 0, .01, -.01])
    moves = [policy.act({'state16': state})[0, 10] for _ in range(45)]
    assert 0 < np.count_nonzero(moves) < 20
    assert moves[-1] == 0
    assert not np.allclose(policy.controller.desired_rotation, rotation)
    policy.reset()
    np.testing.assert_allclose(policy.controller.desired_rotation, rotation)
