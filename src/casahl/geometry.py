"""Camera and robot geometry using only public calibration and observations."""
from dataclasses import dataclass
import numpy as np


def quaternion_matrix(q):
    """xyzw quaternion to rotation matrix; reject invalid sensor data."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 0.01:
        raise ValueError("expected a finite unit xyzw quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    rotation: np.ndarray

    def transform(self, points):
        return np.asarray(points) @ self.rotation.T + self.position

    def inverse_transform(self, points):
        return (np.asarray(points) - self.position) @ self.rotation


def state16_poses(state):
    """Return world-from-base and base-from-hand poses from native State16.

    The hand position is the gripper site while its rotation is the hand body,
    as specified by the reference evaluation's State16 contract.
    """
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("State16 must be a finite vector of length 16")
    return (Pose(state[:3].copy(), quaternion_matrix(state[3:7])),
            Pose(state[7:10].copy(), quaternion_matrix(state[10:14])))


def camera_pose(position, quat_wxyz):
    """Base-from-OpenCV-camera, from an unrandomized MuJoCo camera config."""
    w, x, y, z = quat_wxyz
    mujoco_rotation = quaternion_matrix([x, y, z, w])
    return Pose(np.asarray(position, dtype=np.float64), mujoco_rotation @ np.diag([1., -1., -1.]))


class StereoRig:
    """Rectify the two base-mounted RoboCasa cameras and estimate metric points.

    The default calibration follows RoboCasa's DEFAULT, non-randomized PandaOmron
    camera config; a different camera setup must supply its own poses/intrinsics.
    Image order is left, right and both images must be upright RGB.
    """
    def __init__(self, width=256, height=256, fovy=60.0, left=None, right=None):
        import cv2
        if width <= 0 or height <= 0 or not 0 < fovy < 180:
            raise ValueError("invalid image dimensions or field of view")
        self.width, self.height = width, height
        self.left = left or camera_pose([-0.5, 0.35, 1.05], [0.55623853, 0.29935253, -0.37678665, -0.6775092])
        self.right = right or camera_pose([-0.5, -0.35, 1.05], [0.6775091886520386, 0.3767866790294647, -0.2993525564670563, -0.55623859167099])
        focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
        self.K = np.array([[focal, 0., width/2], [0., focal, height/2], [0., 0., 1.]])
        relative_rotation = self.right.rotation.T @ self.left.rotation
        relative_translation = self.right.rotation.T @ (self.left.position - self.right.position)
        self.R1, self.R2, self.P1, self.P2, self.Q, _, _ = cv2.stereoRectify(
            self.K, None, self.K, None, (width, height), relative_rotation, relative_translation.reshape(3, 1),
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=1)
        self.map_left = cv2.initUndistortRectifyMap(self.K, None, self.R1, self.P1, (width,height), cv2.CV_32FC1)
        self.map_right = cv2.initUndistortRectifyMap(self.K, None, self.R2, self.P2, (width,height), cv2.CV_32FC1)

    def rectify(self, left, right):
        import cv2
        for image in (left, right):
            if image.shape != (self.height, self.width, 3) or image.dtype != np.uint8:
                raise ValueError("expected upright uint8 RGB images of the calibrated size")
        return (cv2.remap(left, *self.map_left, cv2.INTER_LINEAR),
                cv2.remap(right, *self.map_right, cv2.INTER_LINEAR))

    def calibration_support(self, left, right, contrast_threshold=.04):
        """Count positive-depth matches near the predicted epipolar lines.

        Extract features in the original images, where small objects have more
        texture and no synthetic keypoints are introduced by the black border.
        Only the matched coordinates need to be rectified.
        """
        import cv2
        detector = cv2.SIFT_create(contrastThreshold=contrast_threshold)
        keys_l, desc_l = detector.detectAndCompute(left, None)
        keys_r, desc_r = detector.detectAndCompute(right, None)
        if desc_l is None or desc_r is None or len(desc_r) < 2:
            return 0, 0
        pairs = cv2.BFMatcher().knnMatch(desc_l, desc_r, k=2)
        matches = [a for a, b in pairs if a.distance < .75 * b.distance]
        if not matches:
            return 0, 0
        def rectify_pixels(pixels, rotation, projection):
            return cv2.undistortPoints(np.asarray(pixels, dtype=float).reshape(-1, 1, 2),
                                       self.K, None, R=rotation, P=projection)[:, 0]
        a = rectify_pixels([keys_l[m.queryIdx].pt for m in matches], self.R1, self.P1)
        b = rectify_pixels([keys_r[m.trainIdx].pt for m in matches], self.R2, self.P2)
        aligned = (np.abs(a[:, 1] - b[:, 1]) < 2.) & (a[:, 0] > b[:, 0])
        return int(aligned.sum()), len(matches)

    def point_cloud(self, left, right):
        """Return base-frame points, rectified RGB and a validity mask."""
        import cv2
        rect_left, rect_right = self.rectify(left, right)
        gray_l = cv2.cvtColor(rect_left, cv2.COLOR_RGB2GRAY)
        gray_r = cv2.cvtColor(rect_right, cv2.COLOR_RGB2GRAY)
        matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=5,
                    P1=8*25, P2=32*25, disp12MaxDiff=1, uniquenessRatio=10,
                    speckleWindowSize=40, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        # SGBM otherwise drops the leftmost numDisparities columns, even
        # when the true correspondence is well inside the other camera.
        pad = matcher.getNumDisparities()
        gray_l = cv2.copyMakeBorder(gray_l, 0, 0, pad, 0, cv2.BORDER_CONSTANT)
        gray_r = cv2.copyMakeBorder(gray_r, 0, 0, pad, 0, cv2.BORDER_CONSTANT)
        disparity = matcher.compute(gray_l, gray_r)[:, pad:].astype(np.float32) / 16
        rect_points = cv2.reprojectImageTo3D(disparity, self.Q)
        with np.errstate(invalid="ignore"):
            camera_points = rect_points @ self.R1
            base_points = self.left.transform(camera_points)
        valid = (disparity > 0) & np.isfinite(base_points).all(axis=-1)
        valid &= (rect_points[..., 2] > 0.15) & (rect_points[..., 2] < 3.0)
        # Rectification creates black borders; they must never become 3-D points.
        lx,ly=self.map_left; rx,ry=self.map_right
        left_inside=(lx>=0)&(lx<self.width-1)&(ly>=0)&(ly<self.height-1)
        right_inside=(rx>=0)&(rx<self.width-1)&(ry>=0)&(ry<self.height-1)
        yy,xx=np.indices(disparity.shape)
        right_column=np.rint(xx-disparity).astype(np.int32)
        in_range=(right_column>=0)&(right_column<self.width)
        right_ok=right_inside[yy,np.clip(right_column,0,self.width-1)]
        valid &= left_inside & in_range & right_ok
        return base_points, rect_left, valid
