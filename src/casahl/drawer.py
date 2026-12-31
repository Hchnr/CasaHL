"""Select a protruding drawer pull and pinch it from the front."""
from enum import Enum
import re

import cv2
import numpy as np

from .controller import NativeController
from .depth import cloud
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return 'drawer' in words and bool({'open', 'pull'} & words)


def find_pull(points, command):
    """Find bars and round knobs relative to the local vertical facade."""
    x, y, z = np.moveaxis(points, -1, 0)
    facade = points[(np.abs(y) < .99) & (z < .17) & (z > -.17) & (x > .13) & (x < .75)]
    if not len(facade):
        return None
    u = np.rint((facade[:, 1] + 1) * 50).astype(int)
    faces = np.zeros(101)
    for i in np.unique(u):
        patch = facade[(np.abs(i - u) < 4) & (facade[:, 2] < .12)]
        if len(patch) > 24:
            faces[i] = np.median(patch[:, 0])
    extent = faces[u] - facade[:, 0]
    protrusions = facade[(extent > .01) & (extent < .08) &
                         (facade[:, 2] > .018) & (facade[:, 2] < .145)]
    if not len(protrusions):
        return None
    # Cluster in a frontal projection. Thin vertical edges usually belong
    # to the drawer border, and broad regions to appliances or doors.
    cells = np.rint((protrusions[:, 1:] + [1, 0]) / .006).astype(int)
    grid = np.zeros((340, 30), dtype='uint8')
    grid[tuple(cells.T)] = 1
    n, image = cv2.connectedComponents(cv2.dilate(grid, np.ones((3, 3), 'uint8')))
    labels = image[tuple(cells.T)]
    words = set(re.findall(r'[a-z]+', command.lower()))
    side = int('left' in words) - int('right' in words)
    candidates = []
    for i in range(1, n):
        pts = protrusions[labels == i]
        if len(pts) < 15:
            continue
        lo, hi = np.percentile(pts, [2, 98], axis=0)
        depth, width, height = hi - lo
        bar = .04 < width < .32 and .004 < height < .044 and width > 2.5 * height
        knob = .014 < width < .04 and .012 < height < .04 and .6 < width / height < 1.8
        if not (bar or knob) or depth > .075:
            continue
        center = (hi + lo) / 2
        center[0] = lo[0]
        if side and center[1] * side < .04:
            continue
        score = abs(center[1]) + .5 * abs(width - .15)
        candidates.append((score, center))
    return min(candidates, key=lambda c: c[0])[1] if candidates else None


class Phase(str, Enum):
    OBSERVE = 'observe'
    ALIGN = 'align'
    APPROACH = 'approach'
    INSERT = 'insert'
    GRIP = 'grip'
    PULL = 'pull'
    DONE = 'done'
    FAILED = 'failed'


class DrawerPolicy:
    """Pinch a horizontal bar vertically, then pull using the mobile base."""
    def __init__(self, inset=.018, roll=-1, tilt=-.18, standoff=.64, lateral=-.10, retraction=.005):
        if roll not in (-1, 1) or not .0 <= inset <= .05 or not -.5 < tilt < .5 or not .4 < standoff < .7:
            raise ValueError('invalid drawer controller settings')
        self.inset = inset
        self.standoff = standoff
        self.lateral = lateral
        self.retraction = retraction
        self.controller = NativeController(max_command=.68)
        c, s = np.cos(tilt), np.sin(tilt)
        self.controller.desired_rotation = np.array([[0., roll*s, c], [roll, 0., 0.], [0., roll*c, -s]])
        self.reset()

    @property
    def skill(self):
        return self

    def reset(self):
        self.error = self.pull_world = self.start = None
        self.retreat = self.bias = 0.
        self.base_track = []
        self._diag = {}
        self._enter(Phase.OBSERVE)

    def _enter(self, stage):
        self.stage, self.steps, self.recent = stage, 0, []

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
        gap = float(abs(state[14] - state[15]))
        self._diag = dict(stage_before=self.stage.value, eef_position_base=hand.position.tolist(), gripper_gap=gap)
        if self.stage in (Phase.DONE, Phase.FAILED):
            return self.controller.action(state, None, False)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._fail(state, 'missing_drawer_instruction_or_depth')
            pull = find_pull(cloud(observation['depth']), observation['command'])
            if pull is None:
                return self._fail(state, 'no_drawer_pull')
            self.pull_world = base.transform(pull)
            self._diag['perception'] = 'accepted'
            self._enter(Phase.ALIGN)
        target = base.inverse_transform(self.pull_world)
        self.steps += 1
        if self.steps > (140 if self.stage == Phase.APPROACH else 100):
            return self._fail(state, 'stage_timeout')
        self._diag['pull_base'] = target.tolist()
        if self.stage == Phase.ALIGN:
            # Move the base away from the front so that the palm clears the
            # counter lip while the wrist rotates to a horizontal grasp.
            error = target[:2] - [self.standoff, self.lateral]
            action = self.controller.action(state, None, False)
            # Static friction leaves a few cm of residual base error.
            # Resolve it with the arm after settling, not with tiny drives.
            action[0, 7:9] = np.clip(error * 10, -.65, .65)
            if np.linalg.norm(error) < .055:
                action[0, 7:9] = 0
                self._enter(Phase.APPROACH)
            return action
        self.recent = (self.recent + [hand.position])[-8:]
        stalled = len(self.recent) == 8 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .003
        goal = target.copy()
        goal[0] += self.inset
        goal[2] += self.bias
        closed = self.stage in (Phase.GRIP, Phase.PULL)
        if self.stage == Phase.APPROACH:
            goal[0] -= .105
            if np.linalg.norm(goal - hand.position) < .022:
                self._enter(Phase.INSERT)
        elif self.stage == Phase.INSERT:
            if np.linalg.norm(goal - hand.position) < .006 or (stalled and hand.position[0] >= target[0] - .005):
                self._enter(Phase.GRIP)
            elif stalled and not self.bias and abs(target[0] - hand.position[0]) < .022:
                # A finger may hit the bar, pushing the open hand off centre.
                # Clear the bar, then reinsert from the opposite side of that offset.
                self.bias = float(np.clip((target[2] - hand.position[2]) * .6, -.014, .014))
                if abs(self.bias) < .004:
                    self.bias = .004
                self._enter(Phase.APPROACH)
        elif self.stage == Phase.GRIP:
            if self.steps >= 15:
                self.start = hand.position.copy()
                self._enter(Phase.PULL)
        elif self.stage == Phase.PULL:
            goal = self.start.copy()
            distance = target[0] - hand.position[0]
            self.base_track = (self.base_track + [target[0]])[-9:]
            # The base can hit an island or wall before the drawer is open.
            # While the jaws are still loaded, use the remaining arm travel.
            if len(self.base_track) == 9 and np.ptp(self.base_track) < .009 and gap > .004:
                self.retreat = min(.24, self.retreat + self.retraction)
            goal[0] -= self.retreat
            self._diag['arm_retreat'] = self.retreat
            if distance > .42:
                self._enter(Phase.DONE)
            elif distance > .05 and gap < .003:
                return self._fail(state, 'lost_grip')
        self._diag.update(stage_after=self.stage.value, goal_position_base=goal.tolist(), stalled=bool(stalled))
        action = self.controller.action(state, goal, closed)
        if self.stage == Phase.PULL:
            action[0, 7] = -.42
        return action
