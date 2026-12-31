"""Conservative classical-vision scene estimation for pick-place experiments.

This module consumes only RGB and robot state. It does not consult simulator
objects, segmentation IDs, success state, or a neural model. Its supported task
and color vocabulary is deliberately explicit; ambiguous scenes fail closed.
"""
from dataclasses import dataclass
import re
import cv2
import numpy as np

from .geometry import StereoRig, camera_pose, state16_poses


class PerceptionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Detection:
    position: np.ndarray
    pixel: tuple[float, float]
    count: int
    score: float


# OpenCV hue is in [0,179]. These are appearance cues, not identity labels.
_COLORS = {
    "brown": ((4, 25), (70, 255), (35, 235)),
    "orange": ((5, 23), (110, 255), (90, 255)),
    "yellow": ((22, 40), (80, 255), (100, 255)),
    "green": ((35, 90), (55, 255), (35, 255)),
    "red": ((0, 10), (90, 255), (50, 255)),
    "blue": ((95, 135), (75, 255), (40, 255)),
    "white": ((0, 179), (0, 45), (190, 255)),
    "black": ((0, 179), (0, 255), (0, 65)),
    "gray": ((0, 179), (0, 40), (65, 190)),
}


def command_color(command):
    words = set(re.findall(r"[a-z]+", command.lower()))
    found = [name for name in _COLORS if name in words]
    if not ({"cabinet", "cupboard"} & words):
        raise PerceptionError("only placement in an open cabinet is currently supported")
    # Color-free descriptions fall back to generic foreground candidates. If
    # multiple colors occur we do not guess which phrase describes the object.
    return found[0] if len(found) == 1 else None


def find_object(points, rgb, valid, color):
    """Find a compact, colored candidate; reject missing and ambiguous detections."""
    if color is not None and color not in _COLORS:
        raise PerceptionError("unsupported object color")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    bounds = _COLORS[color] if color else ((0,179),(55,255),(35,255))
    mask = cv2.inRange(hsv, np.array([x[0] for x in bounds], np.uint8),
                       np.array([x[1] for x in bounds], np.uint8))
    if color == "red":
        mask |= cv2.inRange(hsv, np.array([170,90,50],np.uint8), np.array([179,255,255],np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for label in range(1, count):
        x,y,w,h,area = stats[label]
        if area < 12 or area > rgb.shape[0]*rgb.shape[1]*0.015 or max(w,h) > 45:
            continue
        group = (labels == label) & valid
        p = points[group]
        p = p[np.isfinite(p).all(axis=1)]
        p = p[(p[:,0] > .15) & (p[:,0] < 1.05) & (np.abs(p[:,1]) < .7) & (p[:,2] > -.15) & (p[:,2] < .85)]
        if len(p) < 5:
            continue
        position = np.median(p, axis=0)
        spread = np.percentile(p,90,axis=0) - np.percentile(p,10,axis=0)
        if np.max(spread) > .20:
            continue
        compactness = area / float(w*h)
        score = float(min(len(p),40) * compactness / (1 + 10*np.linalg.norm(spread)))
        candidates.append(Detection(position, tuple(centroids[label]), len(p), score))
    if not candidates:
        raise PerceptionError("no sufficiently supported colored object candidate")
    candidates.sort(key=lambda d: d.score, reverse=True)
    if len(candidates)>1 and candidates[1].score > candidates[0].score*.9:
        raise PerceptionError("colored object candidates are ambiguous")
    return candidates[0]



def counter_height(points, valid):
    """Find a broad horizontal support surface in the reachable workspace."""
    x, y, z = points.transpose(2, 0, 1)
    workspace = valid & (x > .20) & (x < .72) & (np.abs(y) < .36)
    samples = z[workspace]
    bins = np.arange(.05, .411, .01)
    counts, _ = np.histogram(samples, bins)
    peak = int(counts.argmax())
    if counts[peak] < 20:
        raise PerceptionError("insufficient support for a counter surface")
    near = samples[np.abs(samples - (bins[peak] + .005)) < .012]
    return float(np.median(near))


def find_cabinet_destination(points, rgb, valid, object_position, table_z=None):
    """Estimate the lower opening of an elevated, front-facing cabinet.

    The dominant high vertical surface is a back-wall hypothesis. Use its
    lower extent for height and leave clearance from the wall for release.
    This geometric cue works with painted and low-saturation cabinets too.
    """
    table_z = object_position[2] if table_z is None else table_z
    x, y, z = points.transpose(2, 0, 1)
    mask = valid & (x > .48) & (x < 1.0) & (np.abs(y) < .40)
    mask &= (z > table_z + .36) & (z < table_z + .82)
    elevated = points[mask]
    if len(elevated) < 50:
        raise PerceptionError("insufficient evidence for an elevated cabinet region")
    counts, edges = np.histogram(elevated[:, 0], bins=np.arange(.48, 1.026, .025))
    peak = int(np.argmax(counts))
    wall = elevated[np.abs(elevated[:, 0] - (edges[peak] + .0125)) < .05]
    if len(wall) < 35 or np.ptp(wall[:, 1]) < .08 or np.ptp(wall[:, 2]) < .05:
        raise PerceptionError("cabinet region lacks spatial support")
    center = np.median(wall, axis=0)
    center[0] -= .10
    center[2] = np.percentile(wall[:, 2], 10) + .055
    return Detection(center, (float("nan"), float("nan")), len(wall), len(wall) / len(elevated))


def _regions(image, color):
    """Compact foreground components from hue or local contrast in native pixels."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    contrast = np.linalg.norm(lab.astype(float) - cv2.medianBlur(lab, 31), axis=2)
    if color:
        bounds = _COLORS[color]
        mask = cv2.inRange(hsv, np.uint8([x[0] for x in bounds]), np.uint8([x[1] for x in bounds]))
        if color == "red":
            mask |= cv2.inRange(hsv, (170, 90, 50), (179, 255, 255))
        masks = [mask]
    else:
        masks = [hsv[:, :, 1] > 75, contrast > 38, contrast > 63,
                 (hsv[:, :, 2] < 95) & (contrast > 22)]
    for mask in masks:
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, centers = cv2.connectedComponentsWithStats(closed)
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if not (18 <= area <= 1450 and min(w, h) >= 4 and max(w, h) <= 58 and area > .25*w*h):
                continue
            region = np.s_[y:y+h, x:x+w]
            selected = labels[region] == label
            yield (centers[label], np.median(lab[region][selected], axis=0),
                   np.array([w, h]), int(area), float(contrast[region][selected].mean()))


def _wrist_camera(state16, rig):
    _, hand = state16_poses(state16)
    # Panda XML locates the camera and grip site relative to the hand body.
    camera = hand.transform([.05, 0, -.097])
    rotation = hand.rotation @ camera_pose([0, 0, 0], [0, .707107, .707107, 0]).rotation
    focal = rig.height / (2 * np.tan(np.deg2rad(75.) / 2))
    return camera, rotation, focal


def _wrist_support(image, state16, rig):
    """Return a wrist color consistency score for a proposed base-frame point."""
    camera, rotation, focal = _wrist_camera(state16, rig)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    def support(position, color):
        ray = (position - camera) @ rotation
        if ray[2] < .05:
            return 1.
        x, y = np.rint(ray[:2] * focal / ray[2] + [rig.width/2, rig.height/2]).astype(int)
        if not (5 <= x < rig.width - 5 and 5 <= y < rig.height - 5):
            return 1.
        distances = np.linalg.norm(lab[y-5:y+6, x-5:x+6] - color, axis=2)
        return .55 + .85 * np.exp(-np.percentile(distances, 25) / 35.)
    return support


def _silhouettes(image):
    """Closed edges can localize a gray object against a similarly gray counter."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .6), 35, 80, L2gradient=True)
    kernel = np.ones((3, 3), np.uint8)
    for mask in (edges, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)):
        for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if not (12 < area < 3300 and min(w, h) > 3 and area > .24 * w * h):
                continue
            if x == 0 or y == 0 or x+w >= image.shape[1] or y+h >= image.shape[0]:
                continue
            compact = 4 * np.pi * area / cv2.arcLength(contour, True)**2
            if compact < .08:
                continue
            inside = np.zeros((h, w), np.uint8)
            cv2.drawContours(inside, [contour], -1, 1, -1, offset=(-x, -y))
            core = cv2.erode(inside, kernel, borderValue=0)
            if core.any():
                yy, xx = np.nonzero(inside)
                pixel = np.array([x + xx.mean(), y + yy.mean()])
                color = np.median(lab[y:y+h, x:x+w][core != 0], axis=0)
                yield pixel, color, int(area), compact


def _cross_view_object(rig, rgb, table_z, state16):
    """Triangulate silhouettes using alternate pairs when a side view is blocked."""
    cameras = [(rig.left.position, rig.left.rotation, rig.K[0, 0]),
               (rig.right.position, rig.right.rotation, rig.K[0, 0])]
    indices = [0, 2]
    if state16 is not None:
        wrist = _wrist_camera(state16, rig)
        if wrist[0][2] > table_z + .20:
            cameras.append(wrist)
            indices.append(1)
    regions = []
    for (_, rotation, focal), index in zip(cameras, indices):
        items = list(_silhouettes(rgb[index]))
        if not items:
            regions.append(None)
            continue
        pixels, lab, area, compact = map(np.asarray, zip(*items))
        rays = np.column_stack((pixels - rig.K[:2, 2], np.full(len(items), focal))) @ rotation.T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        regions.append((rays, pixels, lab, area, compact))
    candidates = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if j >= len(regions) or regions[i] is None or regions[j] is None:
            continue
        a, pixels, lab_a, area_a, compact_a = regions[i]
        b, _, lab_b, area_b, compact_b = regions[j]
        ca, _, fa = cameras[i]
        cb, _, fb = cameras[j]
        # Closest approach of two rays. Discard parallel lines and points
        # behind either camera before comparing apparent physical sizes.
        v = cb - ca
        cos = a @ b.T
        da = ((a @ v)[:, None] - cos * (b @ v)) / np.maximum(1. - cos**2, 1e-8)
        db = cos * da - b @ v
        pa = ca + da[:, :, None] * a[:, None]
        pb = cb + db[:, :, None] * b
        err = np.linalg.norm(pa - pb, axis=2)
        pos = (pa + pb) / 2
        x, y, z = pos.transpose(2, 0, 1)
        valid = (err < .022) & (da > .09) & (db > .09) & (cos**2 < .98)
        valid &= (x > .26) & (x < .68) & (abs(y) < .31)
        valid &= (z > table_z + .01) & (z < table_z + .14)
        for u, w in zip(*np.nonzero(valid)):
            size_a = np.sqrt(area_a[u]) * da[u, w] / fa
            size_b = np.sqrt(area_b[w]) * db[u, w] / fb
            appearance = np.linalg.norm(lab_a[u] - lab_b[w])
            if not .012 < min(size_a, size_b) <= max(size_a, size_b) < .16 or appearance > 60:
                continue
            scale = abs(np.log(size_a / size_b))
            quality = (compact_a[u] * compact_b[w])**.35
            quality *= min(size_a / .05, 1.) * min(size_b / .05, 1.)
            quality *= np.exp(-err[u, w] / .016 - appearance / 55 - .7 * scale)
            point = pos[u, w]
            quality *= np.exp(-max(point[0] - .55, 0.) / .1 - max(point[2] - table_z - .06, 0.) / .04)
            candidates.append(Detection(point, tuple(pixels[u]), int(min(area_a[u], area_b[w])), float(quality)))
    if not candidates:
        return None
    best = max(candidates, key=lambda d: d.score)
    if best.score < .09 or any(d.score > .95 * best.score and
                               np.linalg.norm(d.position - best.position) > .06 for d in candidates):
        return None
    return best


def _match_regions(rig, rgb, color, table_z, state16):
    left, right = [list(_regions(image, color)) for image in rgb[::2]]
    if not left or not right:
        return None
    wrist = _wrist_support(rgb[1], state16, rig) if state16 is not None else None
    corrected = []
    for regions, rotation, projection in ((left, rig.R1, rig.P1), (right, rig.R2, rig.P2)):
        pixels = np.array([region[0] for region in regions]).reshape(-1, 1, 2)
        corrected.append(cv2.undistortPoints(pixels, rig.K, None, R=rotation, P=projection)[:, 0])
    candidates = []
    for (pixel, lab, wh, area, contrast), a in zip(left, corrected[0]):
        for (_, other_lab, other_wh, other_area, other_contrast), b in zip(right, corrected[1]):
            if abs(a[1] - b[1]) > 3 or a[0] - b[0] < 1:
                continue
            appearance = np.linalg.norm(lab - other_lab)
            scale = np.linalg.norm(np.log(wh / other_wh))
            if appearance > 55 or scale > 1.:
                continue
            point = cv2.triangulatePoints(rig.P1, rig.P2, a[:, None], b[:, None])[:, 0]
            if abs(point[3]) < 1e-8:
                continue
            pos = rig.left.transform((point[:3] / point[3]) @ rig.R1)
            if not (.20 < pos[0] < .70 and abs(pos[1]) < .35 and table_z + .005 < pos[2] < table_z + .21):
                continue
            compact = np.sqrt(area * other_area / np.prod(wh) / np.prod(other_wh))
            score = compact * (min(area, other_area, 100) / 100.) ** .38
            score *= .7 + min(contrast, other_contrast, 80.) / 80.
            score *= np.exp(-appearance / 60 - .7 * scale - .2 * abs(a[1] - b[1]))
            if wrist is not None:
                score *= wrist(pos, lab)
            candidates.append(Detection(pos, tuple(pixel), min(area, other_area), float(score)))
    if not candidates:
        return None
    candidates.sort(key=lambda d: d.score, reverse=True)
    best = candidates[0]
    if best.score < .13 or any(d.score > .92 * best.score and
                                np.linalg.norm(d.position - best.position) > .06 for d in candidates[1:]):
        return None
    return best


class StereoPerception:
    def __init__(self, rig=None):
        self.rig = rig or StereoRig()

    def estimate(self, rgb, command, state16=None):
        if np.asarray(rgb).shape != (3, 256, 256, 3):
            raise PerceptionError("expected left, wrist, right RGB cameras")
        color = command_color(command)
        aligned, total = self.rig.calibration_support(rgb[0], rgb[2])
        if aligned < 5 or aligned / max(total, 1) < .25:
            # Low-contrast kitchens have few default SIFT features. Require
            # the same epipolar evidence from a denser set of keypoints.
            aligned, total = self.rig.calibration_support(rgb[0], rgb[2], contrast_threshold=.02)
        if aligned < 5 or aligned / max(total, 1) < .25:
            raise PerceptionError("stereo images do not support the assumed camera calibration")
        points, image, valid = self.rig.point_cloud(rgb[0], rgb[2])
        table_z = counter_height(points, valid)
        obj = _match_regions(self.rig, rgb, color, table_z, state16)
        if obj is None:
            x, y, z = points.transpose(2, 0, 1)
            workspace = valid & (x > .20) & (x < .70) & (np.abs(y) < .35)
            workspace &= (z >= table_z + .005) & (z <= table_z + .21)
            try:
                obj = find_object(points, image, workspace, color)
            except PerceptionError:
                # Preserve explicit appearance requirements on color commands.
                obj = None if color else _cross_view_object(self.rig, rgb, table_z, state16)
                if obj is None:
                    raise
        target = find_cabinet_destination(points, image, valid, obj.position, table_z)
        return obj, target
