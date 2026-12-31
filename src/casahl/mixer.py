"""Raise a stand mixer's hinged head using its overhang above the bowl."""
from dataclasses import dataclass
from enum import Enum
import re

import cv2
import numpy as np

from .controller import NativeController
from .depth import cloud
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return {'mixer', 'head'} <= words and bool(words & {'open', 'raise', 'lift'})


@dataclass(frozen=True)
class Head:
    lip: np.ndarray
    span: float
    side: int


def observe_head(points):
    """Find a horizontal housing, then choose the end above the bowl."""
    x, y, z = np.moveaxis(points, -1, 0)
    side = z[(x > .18) & (x < .72) & (np.abs(y) > .22) & (np.abs(y) < .52)]
    counts, edges = np.histogram(side, np.arange(.08, .39, .004))
    if counts.max() < 100:
        return None
    table = float(edges[counts.argmax()] + .002)
    high = points[(x > .12) & (x < .59) & (np.abs(y) < .42) &
                  (z > table + .24) & (z < table + .335)]
    if len(high) < 160:
        return None
    grid = np.zeros((120, 172), np.uint8)
    cells = np.rint((high[:, :2] + [0., .42]) / .005).astype(int)
    grid[tuple(cells.T)] = 1
    n, labels = cv2.connectedComponents(cv2.dilate(grid, np.ones((3, 3), np.uint8)))
    label = labels[tuple(cells.T)]
    candidates = []
    for i in range(1, n):
        p = high[label == i]
        if len(p) < 160:
            continue
        lo, hi = np.quantile(p, [.015, .985], axis=0)
        dx, span, dz = hi - lo
        if not .17 < span < .40 or dx > .22 or dz < .018:
            continue
        # At mid height the narrow pedestal has less lateral extent than
        # the bowl. Compare the visible widths under each end of the head.
        middle = (lo[1] + hi[1]) / 2
        support = y[(x > lo[0] - .08) & (x < lo[0] + .15) & (np.abs(y - middle) < span*.66) &
                    (z > table + .09) & (z < table + .165)]
        if len(support) < 80:
            continue
        # A densely sampled flat pedestal can shift the median. Prefer the
        # outer extents when the bowl clearly overhangs one end.
        extent_center = np.mean(np.quantile(support, [.05, .95]))
        center = extent_center if abs(extent_center - middle) > .008 else np.median(support)
        sign = 1 if center > middle else -1
        nose = p[sign * (p[:, 1] - middle) > span * .06]
        front = float(np.percentile(nose[:, 0], 5))
        lip = np.array([front, middle + sign*span/2, table])
        candidates.append((abs(middle), Head(lip, float(span), sign)))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def opening_height(points, head, offset):
    """Find the widest gap between the rim and the underside of the housing."""
    front, tip, counter = head.lip
    target_y = tip - head.side*offset*head.span
    x, y, z = np.moveaxis(points, -1, 0)
    heights = z[(x > front-.10) & (x < front+.018) & (np.abs(y-target_y) < .018)] - counter
    counts, edges = np.histogram(heights, np.arange(.145, .27, .004))
    free = np.flatnonzero(counts < 2)
    if not len(free):
        return .21
    runs = np.split(free, np.flatnonzero(np.diff(free) > 1) + 1)
    gap = max(runs, key=len)
    return float(np.clip((edges[gap[0]] + edges[gap[-1]+1])/2, .195, .23))


class Phase(str, Enum):
    OBSERVE = 'observe'
    BACK = 'back'
    ALIGN = 'align'
    INSERT = 'insert'
    LIFT = 'lift'
    FAILED = 'failed'
    DONE = 'done'


class MixerPolicy:
    """Slide fingers over the bowl rim and follow the head's rising arc."""
    def __init__(self, tilt=65., height=.202, offset=.32, inset=.044, pressure=.08, roll=42.):
        if not 45 <= tilt <= 90 or not .05 < offset < .6 or not 0 < inset < .11:
            raise ValueError('invalid mixer contact geometry')
        if height is not None and not .13 < height < .28:
            raise ValueError('invalid insertion height')
        if not 0 <= pressure < .15 or not 0 <= roll <= 50:
            raise ValueError('invalid pressure distance')
        self.tilt = tilt
        self.height = height
        self.offset = offset
        self.inset = inset
        self.pressure = pressure
        self.roll = roll
        self.controller = NativeController(max_command=.72)
        self.reset()

    @property
    def skill(self):
        return self

    def reset(self):
        self.error = self.head = self.lip_world = None
        self._diag = {}
        self._enter(Phase.OBSERVE)

    def _enter(self, stage):
        self.count = 0
        self.stage = stage
        self.recent = []

    def diagnostics(self):
        return dict(self._diag)

    def _fail(self, state, reason):
        self.error = reason
        self._diag['reason'] = reason
        self._enter(Phase.FAILED)
        return self.controller.action(state, None, True)

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        eef = hand.position
        self._diag = dict(stage_before=self.stage.value, eef_position_base=eef.tolist())
        if self.stage in (Phase.DONE, Phase.FAILED):
            return self.controller.action(state, None, True)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._fail(state, 'missing_mixer_instruction_or_depth')
            points = cloud(observation['depth'])
            self.head = observe_head(points)
            if self.head is None:
                return self._fail(state, 'missing_mixer_head')
            self.clearance = self.height if self.height is not None else opening_height(points, self.head, self.offset)
            self.lip_world = base.transform(self.head.lip)
            self._diag['perception'] = 'accepted'
            self._enter(Phase.BACK)
        self.count += 1
        if self.count > 90:
            return self._fail(state, 'stage_timeout')
        front, tip, counter = base.inverse_transform(self.lip_world)
        span, side = self.head.span, self.head.side
        y = tip - side * self.offset * span
        z = counter + self.clearance
        self._diag.update(front=float(front), counter=float(counter), span=span, side=side, contact_y=float(y))
        if self.stage == Phase.BACK:
            action = self.controller.action(state, None, True)
            err = np.array([front - .55, y])
            action[0, 7:9] = np.clip(9 * err, -.65, .65)
            if self.count > 10 and front < .30 and self.head.lip[2] - counter < .09:
                action[0, 10] = .6
            elif front > .37 and self.head.lip[2] - counter > .015:
                action[0, 10] = -.45
            if np.linalg.norm(err) < .04 or self.count >= 36:
                self._enter(Phase.ALIGN)
            return action
        angle = np.deg2rad(self.tilt)
        self.recent = (self.recent + [base.transform(eef)])[-8:]
        stalled = len(self.recent) == 8 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .005
        torso = drive = 0.
        goal = np.array([front + self.inset, y, z])
        if self.stage == Phase.ALIGN:
            goal[0] = front - .102
            if np.linalg.norm(eef-goal) < .016 or (stalled and np.linalg.norm(eef-goal) < .08):
                self._enter(Phase.INSERT)
        elif self.stage == Phase.INSERT:
            if eef[0] > goal[0] - .01 or (stalled and self.count > 15):
                self.contact_front = front
                self._enter(Phase.LIFT)
        elif self.stage == Phase.LIFT:
            radius = span*(.85-self.offset)
            rise = np.clip(eef[2]-z, 0., radius)
            angle += np.deg2rad(self.roll)*np.clip((rise+.01)/.065, 0., 1.)
            goal[1] -= side*(radius - np.sqrt(max(radius*radius - rise*rise, 0.)))
            goal[2] += radius + .045
            # Keep the fingers under the overhang when a vertical load
            # deflects the arm. Limit base travel relative to first contact.
            if self.pressure and front > self.contact_front - self.pressure and eef[0] < front + .04:
                drive = .78
            if stalled and eef[2] < goal[2]-.035 and self.head.lip[2] - counter < .14:
                torso = .55
            if eef[2] > goal[2] - .012:
                self._enter(Phase.DONE)
        c, s = np.cos(angle), np.sin(angle)
        self.controller.desired_rotation = np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]])
        self._diag.update(goal_position_base=goal.tolist(), stalled=bool(stalled), stage_after=self.stage.value)
        action = self.controller.action(state, goal, True)
        action[0, 10] = torso
        action[0, 7] = drive
        return action
