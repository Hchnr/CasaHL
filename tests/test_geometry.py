import unittest
import numpy as np

from casahl.geometry import Pose, StereoRig, quaternion_matrix, state16_poses


class GeometryTests(unittest.TestCase):
    def test_pose_roundtrip_and_quaternion(self):
        rotation = quaternion_matrix([0, 0, np.sin(np.pi/4), np.cos(np.pi/4)])
        pose = Pose(np.array([1, 2, 3]), rotation)
        np.testing.assert_allclose(pose.transform([1, 0, 0]), [1, 3, 3], atol=1e-8)
        np.testing.assert_allclose(pose.inverse_transform([1, 3, 3]), [1, 0, 0], atol=1e-8)
        with self.assertRaises(ValueError): quaternion_matrix([0, 0, 0, 0])

    def test_state16_frame_contract(self):
        state=np.array([1,2,3, 0,0,0,1, .3,.2,.1, 0,0,0,1, .02,-.02])
        base, hand=state16_poses(state)
        np.testing.assert_allclose(base.transform(hand.position),[1.3,2.2,3.1])
        with self.assertRaises(ValueError): state16_poses(np.zeros(16))

    def test_synthetic_stereo_plane(self):
        rng=np.random.default_rng(4)
        left=rng.integers(0,256,(256,256,3),dtype=np.uint8)
        right=np.zeros_like(left); disparity=16
        right[:, :-disparity] = left[:, disparity:]
        rig=StereoRig(left=Pose(np.zeros(3),np.eye(3)),right=Pose(np.array([.1,0,0]),np.eye(3)))
        points, _, valid=rig.point_cloud(left,right)
        self.assertGreater(int(valid.sum()), 1000)
        expected=rig.K[0,0]*.1/disparity
        self.assertAlmostEqual(float(np.median(points[valid,2])), expected, delta=.03)

if __name__ == '__main__': unittest.main()
