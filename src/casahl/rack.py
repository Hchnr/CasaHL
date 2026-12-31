"""Slide the upper dishwasher rack while avoiding the protruding outer door."""
from enum import Enum
import re

import numpy as np

from .controller import NativeController
from .depth import cloud
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return {'dishwasher', 'rack', 'top'} <= words and bool(words & {'in', 'out'})


def observe_rack(points):
    """Find the bay above the low tub, then the exposed crossbar."""
    xyz = points.reshape(-1, 3)
    x, y, z = xyz.T
    low = xyz[(np.abs(y) < 1.2) & (z < -.46) & (z > -.638) & (x > -.32) & (x < .74)]
    if len(low) < 100:
        return None
    level = np.bincount(np.rint(-low[:, 2] * 500).astype(int)).argmax() / 500
    floor = low[np.abs(low[:, 2] + level) < .002]
    if len(floor) < 100 or np.ptp(floor[:, 1]) < .15:
        return None
    center = np.median(floor[:, 1])
    # The outer panel slopes down from its lip. Exclude that near half-space
    # to avoid confusing the top of the door for a protruding wire.
    wires = xyz[(np.abs(y - center) < .165) & (z > -.19) & (z < .043) &
                (x > .08) & (x < .62) & (x + .66 * z > .093)]
    if len(wires) < 45:
        return None
    front = wires[wires[:, 0] < np.percentile(wires[:, 0], 3) + .03]
    if len(front) < 15 or np.ptp(front[:, 1]) < .05:
        return None
    return np.array([np.percentile(front[:, 0], 8), center, np.percentile(front[:, 2], 90)])


class Phase(str, Enum):
    OBSERVE = 'observe'
    BACK = 'back'
    ALIGN = 'align'
    APPROACH = 'approach'
    EXTEND = 'extend'
    LOWER = 'lower'
    SLIDE = 'slide'
    DONE = 'done'
    FAILED = 'failed'


class RackPolicy:
    """Enter the gap beside the rack from above, then sweep across the rim."""
    def __init__(self, tilt=.7, standoff=.54, height=.035, offset=0.):
        self.standoff, self.height, self.offset = standoff, height, offset
        self.controller = NativeController(max_command=.76)
        c, s = np.cos(tilt), np.sin(tilt)
        self.controller.desired_rotation = np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]])
        self.reset()

    @property
    def skill(self):
        return self

    def reset(self):
        self.rim_world = self.error = self.outward = None
        self._diag = {}
        self._enter(Phase.OBSERVE)

    def _enter(self, stage):
        self.steps, self.stage, self.recent = 0, stage, []

    def diagnostics(self):
        return dict(self._diag)

    def _fail(self, state, reason):
        self.error = reason
        self._enter(Phase.FAILED)
        self._diag['reason'] = reason
        return self.controller.action(state, None, False)

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        eef = hand.position
        self._diag = dict(stage_before=self.stage.value, eef_position_base=eef.tolist())
        if self.stage in (Phase.FAILED, Phase.DONE):
            return self.controller.action(state, None, False)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._fail(state, 'missing_rack_instruction_or_depth')
            rim = observe_rack(cloud(observation['depth']))
            if rim is None:
                return self._fail(state, 'no_top_rack')
            self.outward = 'out' in re.findall(r'[a-z]+', observation['command'].lower())
            self._diag['perception'] = 'accepted'
            rim[1] -= np.sign(rim[1]) * self.offset
            self.rim_world = base.transform(rim)
            self._enter(Phase.BACK)
        rim = base.inverse_transform(self.rim_world)
        self.steps += 1
        self._diag.update(pull_base=rim.tolist(), outward=self.outward)
        self.recent = (self.recent + [np.r_[rim, eef]])[-10:]
        stopped = len(self.recent) == 10 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .006
        if self.steps > 110:
            return self._fail(state, 'stage_timeout')
        if self.stage in (Phase.BACK, Phase.ALIGN):
            action = self.controller.action(state, None, True)
            if self.stage == Phase.BACK:
                if rim[0] >= self.standoff or stopped:
                    self._enter(Phase.ALIGN)
                else:
                    action[0, 7] = -.58
            elif abs(rim[1] + .10) < .045 or stopped:
                self._enter(Phase.APPROACH)
            else:
                action[0, 8] = np.clip((rim[1] + .10) * 10, -.65, .65)
            return action
        direction = -1 if self.outward else 1
        goal = rim.copy()
        goal[0] -= direction * .055
        goal[2] -= self.height
        if self.stage == Phase.APPROACH:
            if self.outward:
                # Lower the fingers in the opening before reaching under
                # the worktop. A diagonal descent lands on the counter.
                goal[0] = rim[0] - .115
                goal[2] = rim[2] + .065
            else:
                goal[2] = max(.145, rim[2] + .12)
            if np.linalg.norm(eef - goal) < .025 or stopped:
                self._enter(Phase.EXTEND if self.outward else Phase.LOWER)
        elif self.stage == Phase.EXTEND:
            goal[2] = rim[2] + .065
            if eef[0] > goal[0] - .012 or stopped:
                self._enter(Phase.LOWER)
        elif self.stage == Phase.LOWER:
            if eef[2] < goal[2] + .012 or stopped:
                self._enter(Phase.SLIDE)
        elif self.stage == Phase.SLIDE:
            progress = (eef[0] - rim[0]) * direction
            goal[0] = rim[0] + direction * .31
            if progress > .28:
                self._enter(Phase.DONE)
        self._diag.update(goal_position_base=goal.tolist(), stalled=bool(stopped))
        action = self.controller.action(state, goal, True)
        if self.stage == Phase.SLIDE and direction * (eef[0] - rim[0]) > -.025:
            action[0, 7] = direction * .38
        return action
