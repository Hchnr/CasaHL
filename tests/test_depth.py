import numpy as np
import pytest

from casahl.depth import cabinet_grasp, cloud, grasp_geometry
from casahl.geometry import StereoRig
from casahl.perception import PerceptionError


def test_depth_axes_and_missing_wrist_are_not_confused():
    depth = np.ones((3, 256, 256))
    depth[1] *= 8
    depth[2] *= 2
    points = cloud(depth)
    rig = StereoRig()
    for image, camera, distance in zip(points, (rig.left, rig.right), (1, 2)):
        np.testing.assert_allclose(image[127:129, 127:129].mean((0, 1)),
                                   camera.transform([0, 0, distance]), atol=1e-6)
    with pytest.raises(ValueError):
        cloud(depth[0])
    depth[2, 0, 0] = np.nan
    with pytest.raises(ValueError):
        cloud(depth)


def plane(x, y, z):
    coords = np.mgrid[x[0]:x[1]:.004, y[0]:y[1]:.004]
    points = coords.reshape(2, -1).T
    return np.c_[points, np.full(len(points), z)]


def test_object_and_shelf_follow_surface_heights():
    for shift in (0, .04):
        counter = plane((.28, .70), (-.30, .30), .2 + shift)
        block = plane((.39, .49), (-.08, -.03), .25 + shift)
        shelf = plane((.41, .81), (-.20, .25), .68 + shift)
        obj, dest, yaw = cabinet_grasp(np.vstack((counter, block, shelf)))
        np.testing.assert_allclose(obj.position, [.44, -.055, .223 + shift], atol=.005)
        assert .42 < dest.position[0] < .8 and dest.position[2] > .68 + shift
        assert abs(yaw) < .04
        with pytest.raises(PerceptionError):
            cabinet_grasp(np.vstack((counter, shelf)))


def test_pinch_rotation_tracks_long_axis():
    block = plane((-.06, .06), (-.015, .015), .24)
    angle = -.78
    c, s = np.cos(angle), np.sin(angle)
    block[:, :2] = block[:, :2] @ np.array([[c, s], [-s, c]])
    _, yaw, width, length = grasp_geometry(block, .2)
    assert yaw == pytest.approx(angle, abs=.01)
    assert width < .04 and length > .1
