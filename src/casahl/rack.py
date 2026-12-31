"""Sliding shelf manipulation from public depth and base-relative feedback."""
from enum import Enum
import re

import numpy as np

from .depth import cloud
from .controller import NativeController
from .drawer import DrawerPolicy, Phase
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return {'dishwasher', 'rack', 'top'} <= words and bool(words & {'in', 'out'})


def observe_rack(points):
    """Find the bay above a broad low panel, then locate the nearest wire rim."""
    xyz = points.reshape(-1, 3)
    x, y, z = xyz.T
    low = xyz[(np.abs(y) < 1.2) & (z < -.46) & (z > -.638) & (x > -.32) & (x < .74)]
    if len(low) < 100:
        return None
    level = np.bincount(np.rint(-low[:, 2] * 500).astype(int)).argmax() / 500
    door = low[np.abs(low[:, 2] + level) < .002]
    if len(door) < 100 or np.ptp(door[:, 1]) < .15:
        return None
    center = np.median(door[:, 1])
    wires = xyz[(np.abs(y - center) < .18) & (z > -.26) & (z < .035) &
                (x > .075) & (x < .57)]
    if len(wires) < 50:
        return None
    front = wires[wires[:, 0] < np.percentile(wires[:, 0], 2) + .05]
    if len(front) < 15 or np.ptp(front[:, 1]) < .05:
        return None
    return np.array([np.percentile(front[:, 0], 10), center, np.percentile(front[:, 2], 95)])


class DoorPhase(str, Enum):
    BACK = 'back'
    MOVE = 'move'
    TOUCH = 'touch'
    PRESS = 'press'
    CLEAR = 'clear'


def front_edge(points, center):
    """Nearest exposed panel after the base has made space to open the door."""
    x, y, z = np.moveaxis(points, -1, 0)
    pts = points[(np.abs(y - center) < .185) & (z > -.25) & (z < .115) &
                 (x > .12) & (x < 1.10)]
    if len(pts) < 35:
        return None
    front = pts[pts[:, 0] < np.percentile(pts[:, 0], 2) + .042]
    if not len(front):
        return None
    return np.array([np.percentile(front[:, 0], 10), center, np.percentile(front[:, 2], 92)])


class RackPolicy(DrawerPolicy):
    """Approach the exposed edge, then push the panel or pinch the rim and retreat."""
    def __init__(self, tilt=-.18, standoff=.60, offset=.14, height=0., press=.035):
        super().__init__(tilt=tilt, standoff=standoff)
        self.offset, self.height = offset, height
        self.press = press
        self.down = NativeController(max_command=.8)

    def reset(self):
        super().reset()
        self.outward = None
        self.alignment = []
        self.bay = self.edge = None

    def _lower_panel(self, observation, base, eef):
        state = observation['state16']
        self.steps += 1
        bay = base.inverse_transform(self.bay)
        self._diag = dict(stage_before=self.stage.value, eef_position_base=eef.tolist(),
                          bay_base=bay.tolist())
        self.recent = (self.recent + [np.r_[bay, eef]])[-10:]
        stopped = len(self.recent) == 10 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .008
        if self.stage in (DoorPhase.BACK, DoorPhase.MOVE):
            action = self.down.action(state, None, True)
            if self.stage == DoorPhase.BACK:
                if bay[0] > .50 or stopped or self.steps > 50:
                    self._enter(DoorPhase.MOVE)
                else:
                    action[0, 7] = -.64
            elif abs(bay[1] - self.lateral) < .055 or stopped or self.steps > 50:
                edge = front_edge(cloud(observation['depth']), bay[1])
                if edge is None:
                    self._enter(Phase.ALIGN)
                else:
                    self.edge = base.transform(edge)
                    self._enter(DoorPhase.TOUCH)
            else:
                action[0, 8] = np.clip((bay[1] - self.lateral) * 8, -.63, .63)
            return action
        edge = base.inverse_transform(self.edge)
        goal = edge.copy()
        goal[0] += self.press
        if self.stage == DoorPhase.TOUCH:
            goal[2] += .08
            if np.linalg.norm(eef - goal) < .03 or stopped or self.steps > 75:
                self._enter(DoorPhase.PRESS)
        elif self.stage == DoorPhase.PRESS:
            goal[2] = max(-.34, eef[2] - .09)
            goal[0] = max(.23, goal[0] + .56 * min(0., eef[2] - edge[2]))
            if eef[2] < -.28 or stopped or self.steps > 75:
                self._enter(DoorPhase.CLEAR)
        else:
            goal[0] = min(.36, goal[0])
            goal[2] = .19
            if eef[2] > .15 or stopped or self.steps > 75:
                rim = front_edge(cloud(observation['depth']), bay[1])
                if rim is not None:
                    rim[1] += self.side
                    rim[2] += self.height - (0. if self.outward else .045)
                    self.pull_world = base.transform(rim)
                self._enter(Phase.ALIGN)
        self._diag.update(goal_position_base=goal.tolist(), panel_base=edge.tolist())
        return self.down.action(state, goal, True)

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._fail(state, 'missing_rack_instruction_or_depth')
            rim = observe_rack(cloud(observation['depth']))
            if rim is None:
                return self._fail(state, 'no_top_rack')
            self.outward = 'out' in re.findall(r'[a-z]+', observation['command'].lower())
            # Reach on the near side, avoiding the folded door below the rack.
            self.side = -np.sign(rim[1]) * self.offset
            self.bay = base.transform(np.array([0., rim[1], 0.]))
            rim[1] += self.side
            rim[2] += self.height - (0. if self.outward else .045)
            self.pull_world = base.transform(rim)
            self._enter(DoorPhase.BACK if self.press is not None else Phase.ALIGN)
        if isinstance(self.stage, DoorPhase):
            return self._lower_panel(observation, base, hand.position)
        rim = base.inverse_transform(self.pull_world) if self.pull_world is not None else None
        if self.stage == Phase.ALIGN:
            error = rim[:2] - [self.standoff, self.lateral]
            self.alignment = (self.alignment + [error])[-10:]
            stopped = len(self.alignment) == 10 and np.linalg.norm(np.ptp(self.alignment, axis=0)) < .01
            self._diag = dict(stage_before=self.stage.value, pull_base=rim.tolist(),
                              eef_position_base=hand.position.tolist())
            if self.steps == 0:
                self._diag['perception'] = 'accepted'
            self.steps += 1
            if self.steps > 80:
                return self._fail(state, 'rack_out_of_reach')
            action = self.controller.action(state, None, False)
            if np.linalg.norm(error) < .055 or (stopped and np.linalg.norm(rim[:2]) < .76):
                self._enter(Phase.APPROACH)
            else:
                action[0, 7:9] = np.clip(error * 10, -.65, .65)
            return action
        if self.outward or self.stage in (Phase.DONE, Phase.FAILED):
            return super().act(observation)
        self.steps += 1
        goal = rim.copy()
        if self.stage == Phase.APPROACH:
            goal[0] -= .105
            if np.linalg.norm(hand.position - goal) < .034:
                self._enter(Phase.INSERT)
        else:
            goal[0] += .38
            if hand.position[0] > rim[0] + .33:
                self._enter(Phase.DONE)
        self._diag = dict(stage_before=self.stage.value, eef_position_base=hand.position.tolist(),
                          goal_position_base=goal.tolist(), pull_base=rim.tolist())
        if self.steps > 140:
            return self._fail(state, 'stage_timeout')
        action = self.controller.action(state, goal, True)
        if self.stage == Phase.INSERT and hand.position[0] >= rim[0] - .025:
            action[0, 7] = .42
        return action
