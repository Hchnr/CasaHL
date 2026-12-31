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
        # A small true disparity remains observable well to the left of
        # SGBM's maximum search range, including objects near the left edge.
        self.assertGreater(int(valid[:, 32:96].sum()), 8000)
        expected=rig.K[0,0]*.1/disparity
        self.assertAlmostEqual(float(np.median(points[valid,2])), expected, delta=.03)
        aligned, total = rig.calibration_support(left, right)
        self.assertGreater(aligned, 10)
        self.assertGreater(aligned / total, .8)
        wrong, _ = rig.calibration_support(left, np.roll(right, 18, axis=0))
        self.assertLess(wrong, 5)

    def test_raw_region_triangulation_and_neutral_cabinet(self):
        import cv2
        from casahl.perception import _match_regions, counter_height, find_cabinet_destination
        rig = StereoRig()
        rgb = np.full((3, 256, 256, 3), 180, dtype=np.uint8)
        point = np.array([.45, .17, .25])
        for image, camera in ((rgb[0], rig.left), (rgb[2], rig.right)):
            pixel = rig.K @ camera.inverse_transform(point)
            center = tuple(np.rint(pixel[:2] / pixel[2]).astype(int))
            cv2.circle(image, center, 7, (160, 85, 40), -1)
        obj = _match_regions(rig, rgb, "brown", .22, None)
        self.assertIsNotNone(obj)
        np.testing.assert_allclose(obj.position, point, atol=.015)
        # Gray cabinets must not require a wood hue. The dominant elevated
        # wall has a visible lower edge, and release belongs in front of it.
        points = np.zeros((40, 60, 3))
        points[:, :, 1] = np.linspace(-.3, .3, 60)
        points[:20, :, 0] = np.linspace(.3, .6, 20)[:, None]
        points[:20, :, 2] = .22
        points[20:, :, 0] = .75
        points[20:, :, 2] = np.linspace(.73, .94, 20)[:, None]
        valid = np.ones(points.shape[:2], dtype=bool)
        table = counter_height(points, valid)
        self.assertAlmostEqual(table, .22)
        cabinet = find_cabinet_destination(points, np.full_like(points, 128, dtype=np.uint8),
                                            valid, obj.position, table)
        self.assertGreater(cabinet.position[0], .55)
        self.assertLess(cabinet.position[0], .75)
        self.assertTrue(.73 < cabinet.position[2] < .83)

if __name__ == '__main__': unittest.main()
