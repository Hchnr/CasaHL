"""Public image geometry tests for the low-chroma fallback."""
import cv2
import numpy as np
import pytest

from casahl.geometry import StereoRig
from casahl.perception import _cross_view_object


def scene():
    rig = StereoRig()
    # A downward-facing gripper. For this pose the wrist camera faces down
    # with image right along -Y and image down along -X in the base frame.
    state = np.r_[np.zeros(6), 1., .25, 0., .6, 1., np.zeros(5)]
    point = np.array([.42, .09, .26])
    images = np.full((3, 256, 256, 3), 154, np.uint8)
    wrist_ray = np.array([-point[1], .30 - point[0], .697 - point[2]])
    cameras = [(rig.left.inverse_transform(point), rig.K[0, 0]),
               (wrist_ray, 128 / np.tan(np.deg2rad(37.5))),
               (rig.right.inverse_transform(point), rig.K[0, 0])]
    for image, (ray, focal) in zip(images, cameras):
        center = tuple(np.rint(ray[:2] * focal / ray[2] + 128).astype(int))
        radius = round(.03 * focal / ray[2])
        cv2.circle(image, center, radius, (119, 119, 119), -1)
    return rig, state, point, images


@pytest.mark.parametrize('occluded', [0, 1, 2])
def test_neutral_object_with_one_occluded_view(occluded):
    rig, state, point, images = scene()
    images[occluded] = 154
    result = _cross_view_object(rig, images, .22, state if occluded != 1 else None)
    assert result is not None
    np.testing.assert_allclose(result.position, point, atol=.009)


def test_reject_unsupported_or_below_counter_silhouettes():
    rig, state, _, images = scene()
    assert _cross_view_object(rig, images, .30, state) is None
    images[2] = 154
    assert _cross_view_object(rig, images, .22, None) is None
    images[0] = 154
    assert _cross_view_object(rig, images, .22, state) is None
