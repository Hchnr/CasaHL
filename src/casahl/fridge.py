"""Push one or both vertical refrigerator doors closed using public depth."""
from dataclasses import dataclass
from enum import Enum
import re

import numpy as np

from .controller import NativeController
from .depth import cloud
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return bool(words & {'close', 'shut'}) and bool(words & {'fridge', 'refrigerator'})


@dataclass(frozen=True)
class Panel:
    edge_x: float
    side_y: float
    face_x: float

    @property
    def radius(self):
        return self.face_x - self.edge_x


def panels(points):
    """Use the lower central facade to distinguish open doors from the body.

    The terminal edge of each door protrudes well beyond the lower facade.
    Keep only tall surfaces on each side to suppress counter edges and handles.
    """
    x, y, z = np.moveaxis(points, -1, 0)
    lower = x[(np.abs(y) < .18) & (x > .36) & (x < .95) & (z > -.39) & (z < -.07)]
    if len(lower) < 100:
        return []
    face = float(np.median(lower))
    result = []
    for sign in (1, -1):
        side = points[(x > -.34) & (x < face - .12) & (sign*y > .16) &
                      (sign*y < .90) & (z > .26) & (z < .54)]
        if len(side) < 120:
            continue
        # An adjacent counter or side wall can be closer than either door.
        # Isolate the horizontal run anchored at the fridge before fitting
        # the leading edge and cap knob overhang relative to that panel.
        by_x = side[np.argsort(side[:, 0])]
        gaps = np.flatnonzero(np.diff(by_x[:, 0]) > .10)
        if gaps.size:
            side = by_x[gaps[-1]+1:]
        if len(side) < 120:
            continue
        front = float(np.percentile(side[:, 0], 3))
        edge = side[side[:, 0] < front + .08]
        if len(edge) < 45 or np.ptp(edge[:, 2]) < .075:
            continue
        back = side[side[:, 0] > front + .065]
        outer = float(np.percentile(sign * edge[:, 1], 90))
        if len(back) > 50:
            outer = min(outer, float(np.median(sign * back[:, 1])) + .12)
        if .21 < face - front < 1.15:
            result.append(Panel(front, sign * outer, face))
    return result


class Phase(str, Enum):
    OBSERVE = 'observe'
    BACK = 'back'
    OUTSIDE = 'outside'
    ENGAGE = 'engage'
    SWEEP = 'sweep'
    PUSH = 'push'
    FAILED = 'failed'
    DONE = 'done'


class FridgePolicy:
    """Back out before changing sides. Push from a door's outer surface.

    The arm supplies a compliant contact point. The mobile base follows
    errors measured in the initial robot frame, including any contact drift.
    """
    def __init__(self, reach=.36, inset=.42, speed=.90, clearance=.14, far_first=True):
        if not .24 <= reach <= .6 or not .1 <= inset <= .6 or not .4 <= speed <= 1:
            raise ValueError('invalid reach, inset or speed')
        if not .07 <= clearance <= .3:
            raise ValueError('invalid door clearance')
        self.reach = reach
        self.inset = inset
        self.speed = speed
        self.clearance = clearance
        self.far_first = far_first
        self.controller = NativeController(max_command=.65)
        self.reset()

    @property
    def skill(self):
        return self

    def reset(self):
        self.error = self.origin = None
        self.doors = []
        self.arm = np.array([self.reach, 0., .38])
        self._diag = {}
        self._enter(Phase.OBSERVE)

    def _enter(self, stage):
        self.stage = stage
        self.count = 0
        self.recent = []
        self.extend = False

    def diagnostics(self):
        return dict(self._diag)

    def _fail(self, state, reason):
        self.error = reason
        self._diag['reason'] = reason
        self._enter(Phase.FAILED)
        return self.controller.action(state, None, False)

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        self._diag = dict(stage_before=self.stage.value, eef_position_base=hand.position.tolist())
        if self.stage in (Phase.DONE, Phase.FAILED):
            return self.controller.action(state, None, False)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._fail(state, 'missing_fridge_instruction_or_depth')
            self.doors = panels(cloud(observation['depth']))
            if not self.doors:
                return self._fail(state, 'missing_vertical_panel')
            if self.far_first:
                self.doors.sort(key=lambda panel: abs(panel.side_y), reverse=True)
            self.origin = base
            self._diag['perception'] = 'accepted'
            self._enter(Phase.BACK)
        self.count += 1
        if self.count > 120:
            return self._fail(state, 'stage_timeout')
        door = self.doors[0]
        pos = self.origin.inverse_transform(base.transform(hand.position))
        self.recent = (self.recent + [pos])[-10:]
        stalled = len(self.recent) == 10 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .015
        sign = np.sign(door.side_y)
        tip, outer = door.edge_x, door.side_y
        clear = tip - self.clearance
        flank = outer + sign * .12
        contact = tip + self.inset * door.radius
        sweep = door.radius * .66
        end = outer - sign * sweep
        x, y = pos[:2]
        if self.stage == Phase.BACK:
            goal = [clear, y]
            if x < clear + .025 or (stalled and x < tip - .07):
                self._enter(Phase.OUTSIDE)
        elif self.stage == Phase.OUTSIDE:
            goal = [clear, flank]
            if sign * (flank - y) < .025 or (stalled and sign * (y - outer) > .048):
                self._enter(Phase.ENGAGE)
        elif self.stage == Phase.ENGAGE:
            goal = [contact, flank]
            if x > contact - .025 or (x > tip + .025 and stalled) or hand.position[0] < .17:
                self._enter(Phase.SWEEP)
        elif self.stage == Phase.SWEEP:
            # As the contact travels toward the center, move forward along
            # the circle around the estimated hinge to stay on the panel.
            fraction = np.clip(sign * (outer - y) / sweep, 0., 1.)
            goal = [door.face_x - (door.face_x - contact) * np.sqrt(1 - fraction**2), end]
            if fraction > .9 or (stalled and fraction > .1):
                self._enter(Phase.PUSH)
        elif self.stage == Phase.PUSH:
            goal = [door.face_x + .035, end]
            if x > door.face_x or (self.count > 12 and stalled):
                self.doors.pop(0)
                self._enter(Phase.BACK if self.doors else Phase.DONE)
        error = np.r_[np.asarray(goal) - pos[:2], 0.]
        local = (base.rotation.T @ self.origin.rotation @ error)[:2]
        velocity = np.where(np.abs(local) > .018,
                            np.sign(local) * np.clip(6*np.abs(local), .35, self.speed), 0.)
        # If the base is blocked by a counter, complete the approach with
        # the arm instead. Preserve that reach as we round the door edge.
        if stalled and self.stage in (Phase.BACK, Phase.OUTSIDE, Phase.ENGAGE):
            self.extend = True
        if self.extend:
            self.arm[:2] = np.clip(hand.position[:2] + local, [.17, -.53], [.56, .53])
        elif self.stage == Phase.SWEEP:
            self.arm[1] = np.sign(self.arm[1]) * max(abs(self.arm[1]) - .015, 0.)
        elif self.stage == Phase.PUSH:
            self.arm[0] = max(self.arm[0], self.reach)
        action = self.controller.action(state, self.arm, True)
        action[0, 7:9] = velocity
        self._diag.update(stage_after=self.stage.value, eef_initial=pos.tolist(),
                          goal_initial=np.array(goal).tolist(), stalled=bool(stalled),
                          edge_x=tip, side_y=outer, face_x=door.face_x, remaining=len(self.doors),
                          arm_goal=self.arm.tolist())
        return action
