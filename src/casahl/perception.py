"""Conservative classical-vision scene estimation for pick-place experiments.

This module consumes only RGB and robot state. It does not consult simulator
objects, segmentation IDs, success state, or a neural model. Its supported task
and color vocabulary is deliberately explicit; ambiguous scenes fail closed.
"""
from dataclasses import dataclass
import re
import cv2
import numpy as np

from .geometry import StereoRig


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


def find_cabinet_destination(points, rgb, valid, object_position):
    """Estimate an elevated wood-colored region from stereo geometry.

    This is an experimental cue, not a proof that the region is an accessible
    cabinet floor. It intentionally rejects unsupported or weak observations.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = valid & (hsv[:,:,0] >= 5) & (hsv[:,:,0] <= 30) & (hsv[:,:,1] >= 25) & (hsv[:,:,1] <= 180)
    mask &= (points[:,:,0] > .15) & (points[:,:,0] < 1.1) & (np.abs(points[:,:,1]) < .65)
    mask &= (points[:,:,2] > object_position[2] + .20) & (points[:,:,2] < object_position[2] + .9)
    p = points[mask]
    if len(p) < 100:
        raise PerceptionError("insufficient evidence for an elevated cabinet region")
    edges=np.arange(object_position[2]+.20, object_position[2]+.925, .025)
    counts,_=np.histogram(p[:,2], bins=edges)
    i=int(np.argmax(counts))
    if counts[i] < 35:
        raise PerceptionError("cabinet region lacks a stable height")
    region=p[(p[:,2]>=edges[i]) & (p[:,2]<edges[i+1])]
    center=np.median(region,axis=0)
    # Leave release height above the visible shelf surface.
    center[2] += .07
    return Detection(center, (float('nan'),float('nan')), len(region), float(counts[i]/len(p)))


class StereoPerception:
    def __init__(self, rig=None):
        self.rig = rig or StereoRig()

    def estimate(self, rgb, command):
        if np.asarray(rgb).shape != (3,256,256,3):
            raise PerceptionError("expected left, wrist, right RGB cameras")
        color=command_color(command)
        # Verify calibration against public image correspondences. This does not
        # guarantee depth accuracy but avoids acting on obviously invalid rigs.
        left,right=self.rig.rectify(rgb[0],rgb[2])
        detector=cv2.SIFT_create()
        key1,desc1=detector.detectAndCompute(left,None)
        key2,desc2=detector.detectAndCompute(right,None)
        if desc1 is None or desc2 is None:
            raise PerceptionError("insufficient visual texture to check stereo calibration")
        pairs=cv2.BFMatcher().knnMatch(desc1,desc2,k=2)
        matches=[pair[0] for pair in pairs if len(pair)==2 and pair[0].distance < .75*pair[1].distance]
        aligned=sum(1 for m in matches if abs(key1[m.queryIdx].pt[1]-key2[m.trainIdx].pt[1])<4
                    and key1[m.queryIdx].pt[0]-key2[m.trainIdx].pt[0]>0)
        if aligned < 6 or aligned / max(len(matches),1) < .4:
            raise PerceptionError("stereo images do not support the assumed camera calibration")
        points, image, valid=self.rig.point_cloud(rgb[0],rgb[2])
        obj=find_object(points,image,valid,color)
        target=find_cabinet_destination(points,image,valid,obj.position)
        return obj,target
