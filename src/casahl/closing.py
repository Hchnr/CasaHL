"""Locate a lowered appliance door and push it up around its horizontal hinge."""
from dataclasses import dataclass
from enum import Enum
import re

import numpy as np

from .controller import NativeController
from .depth import cloud
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return bool(words & {'close', 'shut'}) and {'toaster', 'oven', 'door'} <= words


@dataclass(frozen=True)
class Door:
    lip: np.ndarray
    width: float
    radius: float
    counter: float


def observe_door(points):
    """Fit the near edge over the counter and the face behind it.

    Use both views. A partially transparent glass panel can return the depth
    of the counter, so only the protruding frame is required.
    """
    x, y, z = np.moveaxis(points, -1, 0)
    side = z[(x > .18) & (x < .72) & (np.abs(y) > .23) & (np.abs(y) < .53)]
    count, bins = np.histogram(side, np.arange(.05, .41, .005))
    if count.max() < 100:
        return None
    table = float(np.median(side[np.abs(side - (bins[count.argmax()] + .0025)) < .005]))
    low = points[(x > .07) & (x < .64) & (np.abs(y) < .41) &
                 (z > table + .015) & (z < table + .16)]
    if len(low) < 100:
        return None
    # Start with the central strip to avoid neighboring appliances, then
    # follow the continuous edge sideways to recover the panel width.
    central = low[np.abs(low[:, 1]) < .16]
    if len(central) < 60:
        return None
    near = np.quantile(central[:, 0], .02)
    edge = low[(np.abs(low[:, 0] - near) < .025) & (low[:, 2] < table + .14)]
    if len(edge) < 45:
        return None
    ordered = edge[np.argsort(edge[:, 1])]
    runs = np.split(ordered, np.flatnonzero(np.diff(ordered[:, 1]) > .017) + 1)
    edge = max(runs, key=lambda p: np.ptp(p[:, 1]))
    lo, hi = np.percentile(edge[:, 1], [2, 98])
    width, center = float(hi - lo), float((hi + lo) / 2)
    if not .16 < width < .61 or len(edge) < 45:
        return None
    front = float(np.percentile(edge[:, 0], 5))
    top = float(np.percentile(edge[:, 2], 85))
    face = x[(x > front + .12) & (x < .85) & (np.abs(y - center) < .75 * width) &
             (z > table + .15) & (z < table + .40)]
    if len(face) < 120:
        return None
    radius = float(np.percentile(face, 5) - front)
    if not .13 < radius < .39:
        return None
    return Door(np.array([front, center, top]), width, radius, table)


def panel_still_low(points, lip, width, hand):
    """Check for the old leading edge beside the fingers after a push."""
    x, y, z = np.moveaxis(points, -1, 0)
    exposed = ((np.abs(y - lip[1]) < width * .46) & (np.abs(y - hand[1]) > .07)
               & (np.abs(x - lip[0]) < .035) & (np.abs(z - lip[2]) < .022))
    visible = y[exposed]
    return len(visible) > 25 and np.ptp(visible) > .045


class Phase(str, Enum):
    OBSERVE = 'observe'
    BACK = 'back'
    ALIGN = 'align'
    LOWER = 'lower'
    SCOOP = 'scoop'
    LIFT = 'lift'
    PUSH = 'push'
    DONE = 'done'
    FAILED = 'failed'


class ClosingPolicy:
    """Move clear of the panel, then get under the lip and follow its arc.

    The approach angle is measured from vertical and the lateral offset as
    a fraction of the measured width. All targets follow the observed base.
    """
    def __init__(self, tilt=25., offset=0., lift=.52, center=.22):
        if not 0 <= tilt <= 85 or not -.45 <= offset <= .45 or not .1 <= lift <= 1:
            raise ValueError('invalid tilt, offset or lift')
        if not 0 <= center <= .40:
            raise ValueError('invalid centering limit')
        self.tilt = float(tilt)
        self.lift = lift
        self.center = center
        self.offset = float(offset)
        self.controller = NativeController(max_command=.80)
        self.reset()

    @property
    def skill(self):
        return self

    def reset(self):
        self.door = self.lip_world = None
        self.retries = 0
        self.error = None
        self._diag = {}
        self._enter(Phase.OBSERVE)

    def _enter(self, stage):
        self.stage = stage
        self.count = 0
        self.recent = []

    def diagnostics(self):
        return dict(self._diag)

    def _stop(self, state, reason):
        self.error = reason
        self._enter(Phase.FAILED)
        self._diag['reason'] = reason
        return self.controller.action(state, None, False)

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        eef = hand.position
        self._diag = dict(stage_before=self.stage.value, eef_position_base=eef.tolist())
        if self.stage in (Phase.DONE, Phase.FAILED):
            return self.controller.action(state, None, False)
        self.count += 1
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._stop(state, 'missing_door_instruction_or_depth')
            self.door = observe_door(cloud(observation['depth']))
            if self.door is None:
                return self._stop(state, 'no_horizontal_door')
            self.lip_world = base.transform(self.door.lip)
            self._diag['perception'] = 'accepted'
            self._enter(Phase.BACK)
        lip = base.inverse_transform(self.lip_world)
        x, y, z = lip
        table = z - self.door.lip[2] + self.door.counter
        r = self.door.radius
        # Move the contact point towards the arm's sagittal plane, within
        # the central portion of the frame. Try the edge on a second pass.
        offset = self.offset if not self.retries else (-.31 if y > 0 else .31)
        y += offset * self.door.width
        if not self.retries:
            limit = self.center * self.door.width
            y -= np.clip(y, -limit, limit)
        self._diag.update(lip_base=lip.tolist(), width=self.door.width, radius=r, counter=float(table),
                          retries=self.retries)
        if self.count > 85:
            return self._stop(state, 'stage_timeout')
        self.recent = (self.recent + [eef])[-7:]
        stalled = len(self.recent) == 7 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .004
        if self.stage == Phase.BACK:
            # Back away until there is space for the palm in front of the lip.
            action = self.controller.action(state, None, True)
            if x < .39 and self.count < 28:
                action[0, 7] = np.clip(6 * (x - .42), -.65, -.36)
            else:
                self._enter(Phase.ALIGN)
            return action
        angle = np.deg2rad(self.tilt if not self.retries else 23.)
        c, s = np.cos(angle), np.sin(angle)
        self.controller.desired_rotation = np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]])
        goal = np.array([x - .063, y, z + .09])
        self._diag['finger_axis'] = hand.rotation[:, 2].tolist()
        torso = forward = 0.
        if self.stage == Phase.ALIGN:
            if np.linalg.norm(eef - goal) < .025:
                self._enter(Phase.LOWER)
        elif self.stage == Phase.LOWER:
            goal[2] = table + .013
            if (np.linalg.norm(eef - goal) < .009 or (self.count >= 20 and eef[2] < table + .034)
                    or (stalled and eef[2] < z - .02)):
                self._enter(Phase.SCOOP)
        elif self.stage == Phase.SCOOP:
            goal = np.array([x + .035, y, table + .014])
            if self.count > 15 and eef[0] < x - .038:
                goal[2] += .022
            if eef[0] > x + .021 or (self.count >= 14 and eef[0] > x - .038):
                self._enter(Phase.LIFT)
        elif self.stage == Phase.LIFT:
            # Compute arc progress from measured hand height. The small
            # inward bias maintains pressure as contact moves up the door.
            dz = np.clip(eef[2] - z + .07, .0, r)
            goal = np.array([x + r - np.sqrt(r*r - dz*dz) + .025, y, table + .05 + self.lift*r])
            if self.count > 12 and eef[2] < table + .08 and self.door.counter - table < .14:
                # The panel or handle can pin the hand against the counter.
                # Drive the vertical joint while easing pressure into the lip.
                torso = .5
                goal[0] = eef[0] + .009
            if eef[2] > table + .035 + self.lift*r or (stalled and eef[2] > table + .075):
                self._enter(Phase.PUSH)
        elif self.stage == Phase.PUSH:
            goal = np.array([x + r + .055, y, table + .05 + self.lift*r])
            if self.count > 7 and x > .295:
                forward = .40
            if np.linalg.norm(goal - eef) < .015 or (stalled and self.count > 20 and x < .30):
                if not self.retries and panel_still_low(cloud(observation['depth']), lip,
                                                        self.door.width, eef):
                    self.retries += 1
                    self._enter(Phase.BACK)
                else:
                    self._enter(Phase.DONE)
                forward = 0.
        self._diag.update(stage_after=self.stage.value, goal_position_base=goal.tolist(), stalled=bool(stalled))
        action = self.controller.action(state, goal, True)
        action[0, 7], action[0, 10] = forward, torso
        return action
