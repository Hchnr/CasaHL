"""Reconstruct calibrated point clouds from optional public metric depth."""
from functools import lru_cache

import numpy as np

from .geometry import StereoRig


@lru_cache(maxsize=1)
def _rays():
    rig = StereoRig()
    # Use pixel centers. MuJoCo's depth image stores axial distance.
    y, x = np.indices((rig.height, rig.width), dtype=np.float32) + .5
    uv1 = np.stack((x, y, np.ones_like(x)), axis=-1)
    rays = uv1 @ np.linalg.inv(rig.K).T
    cameras = (rig.left, rig.right)
    return (np.stack([rays @ pose.rotation.T for pose in cameras]).astype('f'),
            np.stack([pose.position for pose in cameras]).astype('f')[:, None, None, :])


def cloud(depth):
    """Map the left and right depth views to the robot base, in metres."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.shape != (3, 256, 256) or not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError('expected three 256x256 nonnegative metric depth images')
    rays, origins = _rays()
    return origins + depth[::2, :, :, None] * rays


def _plane(points, low, high):
    """Locate a horizontal support by the mode of its measured heights."""
    sample = points[(points[:, 2] > low) & (points[:, 2] < high)]
    if len(sample) < 100:
        return None
    bins = np.rint(sample[:, 2] * 500).astype(int)
    height = np.bincount(bins).argmax() / 500
    surface = sample[np.abs(sample[:, 2] - height) < .003]
    if len(surface) < 100 or np.ptp(surface[:, 1]) < .12:
        return None
    return surface


def tabletop_components(points, table):
    """Cluster points sitting above a counter in a 5 mm overhead grid."""
    import cv2
    x, y, z = points.T
    above = points[(x > .20) & (x < .80) & (np.abs(y) < .42) &
                   (z > table + .008) & (z < table + .285)]
    if not len(above):
        return
    cells = np.rint(above[:, :2] * 200).astype(int) + [0, 100]
    grid = np.zeros((180, 200), dtype=np.uint8)
    grid[tuple(cells.T)] = 1
    count, image = cv2.connectedComponents(cv2.dilate(grid, np.ones((3, 3), 'uint8')))
    labels = image[tuple(cells.T)]
    for i in range(1, count):
        cluster = above[labels == i]
        if len(cluster) < 18:
            continue
        lo, hi = np.percentile(cluster, [1, 99], axis=0)
        if (np.min((hi - lo)[:2]) < .012 or np.max((hi - lo)[:2]) > .235
                or lo[2] > table + .065 or hi[2] > table + .26):
            continue
        yield cluster


def grasp_geometry(cluster, table):
    """Estimate an overhead pinch across the short axis of a visible object."""
    lo, hi = np.percentile(cluster, [1, 99], axis=0)
    height = hi[2] - table
    # Pinch tall objects below their rim, near the top of the finger stroke.
    section = cluster[cluster[:, 2] > hi[2] - .058]
    if len(section) < 15:
        section = cluster
    xy = section[:, :2]
    _, axes = np.linalg.eigh(np.cov(xy.T))
    xy_bounds = np.percentile(xy @ axes, [1, 99], axis=0)
    width, length = xy_bounds[1] - xy_bounds[0]
    midpoint = axes @ xy_bounds.mean(axis=0)
    yaw = np.arctan2(axes[1, 1], axes[0, 1])
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    if length < 1.35 * width:
        yaw = 0.
    grip = np.r_[midpoint, table + max(.012, height * .46, height - .041)]
    return grip, float(yaw), width, length


def cabinet_grasp(points):
    """Find an accessible countertop object and the lower open shelf."""
    from .perception import Detection, PerceptionError
    xyz = points.reshape(-1, 3)
    x, y, z = xyz.T
    center = xyz[(x > .22) & (x < .74) & (np.abs(y) < .38)]
    surface = _plane(center, .09, .37)
    if surface is None:
        raise PerceptionError('no counter plane in depth')
    table = np.median(surface[:, 2])
    shelf = _plane(xyz[(x > .32) & (x < .92) & (np.abs(y) < .40)], table + .30, table + .68)
    if shelf is None:
        raise PerceptionError('no open elevated shelf in depth')
    choices = []
    for cluster in tabletop_components(xyz, table):
        grip, yaw, width, length = grasp_geometry(cluster, table)
        if not (.24 < grip[0] < .70 and abs(grip[1]) < .34):
            continue
        # Prefer a free-standing object within reach. Large, wide foreground
        # components are often fixtures or clutter against the back wall.
        penalty = abs(grip[1]) + 2 * abs(grip[0] - .44) + 3 * max(width - .085, 0)
        penalty += 2 * max(length - .18, 0)
        choices.append((penalty, grip, yaw, len(cluster)))
    if not choices:
        raise PerceptionError('no distinct tabletop cluster in depth')
    penalty, grip, yaw, n = min(choices, key=lambda c: c[0])
    front, back = np.percentile(shelf[:, 0], [3, 97])
    target = np.array([min(front + .18, back - .055), np.median(shelf[:, 1]),
                       np.median(shelf[:, 2]) + .065])
    return (Detection(grip, (np.nan, np.nan), n, 1 / (1 + penalty)),
            Detection(target, (np.nan, np.nan), len(shelf), 1.), yaw)
