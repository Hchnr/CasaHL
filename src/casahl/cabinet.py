"""Open cabinet panels by locating and pulling their vertical handles."""
from enum import Enum
import re

import cv2
import numpy as np

from .controller import NativeController
from .depth import cloud
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return 'open' in words and bool(words & {'cabinet', 'cupboard'}) and not words & {'place', 'put'}


def handles(points, multiple):
    """Find slender vertical bars that protrude from the dominant facade."""
    x, y, z = np.moveaxis(points, -1, 0)
    surface = x[(x > .18) & (x < .68) & (np.abs(y) < .40) & (z > .77) & (z < 1.01)]
    counts, edges = np.histogram(surface, np.arange(.18, .72, .006))
    if counts.max() < 100:
        return []
    front = edges[counts.argmax()] + .003
    bars = []
    # Shallow ornamentation can connect handles to a decorative frame.
    # Search a deeper relief first, then allow narrow, low-profile bars.
    for near, relief in ((.125, .065), (.075, .025), (.075, .018), (.075, .012)):
        q = points[(x > front - near) & (x < front - relief) & (np.abs(y) < .65) &
                   (z > .24) & (z < 1.035)]
        cells = np.rint((q[:, 1:] + [.66, 0]) / .005).astype(int)
        grid = np.zeros((270, 220), dtype=np.uint8)
        grid[tuple(cells.T)] = 1
        n, image = cv2.connectedComponents(cv2.dilate(grid, np.ones((3, 3), 'uint8')))
        labels = image[tuple(cells.T)]
        for j in range(1, n):
            p = q[labels == j]
            if len(p) < 40:
                continue
            lo, hi = np.percentile(p, [3, 97], axis=0)
            depth, width, height = hi - lo
            if not (.005 < width < .044 and .065 < height < .31 and depth < .032 and height > 3*width):
                continue
            bar = (lo + hi) / 2
            bar[0] = lo[0]
            if not any(np.linalg.norm(bar - other) < .05 for other in bars):
                bars.append(bar)
    bars.sort(key=lambda b: abs(b[1]) + .4*abs(.88-b[2]))
    if not multiple:
        return bars[:1]
    pairs = [(a, b) for a in bars for b in bars
             if .045 < a[1] - b[1] < .165 and np.linalg.norm((a - b)[[0, 2]]) < .04]
    if not pairs:
        return []
    return list(min(pairs, key=lambda pair: abs(pair[0][1]+pair[1][1]) + .8*abs(.88-pair[0][2])))


def opening_side(points, handle, default):
    """Disambiguate a single panel from its displacement after pulling.

    Look just above the grip to suppress the arm and the counter. Ignore
    small offsets, for which a barely open handle can cross the panel seam.
    """
    x, y, z = np.moveaxis(points - handle, -1, 0)
    panel = (x < -.085) & (x > -.51) & (np.abs(y) < .43) & (z > .06) & (z < .23)
    if np.count_nonzero(panel) < 120:
        return default
    edge = y[panel & (x < np.percentile(x[panel], 5) + .055)]
    if len(edge) < 40 or np.ptp(edge) > .21:
        return default
    displacement = np.median(edge)
    return int(np.sign(displacement)) if abs(displacement) > .065 else default


class Phase(str, Enum):
    OBSERVE = 'observe'
    ALIGN = 'align'
    APPROACH = 'approach'
    INSERT = 'insert'
    GRIP = 'grip'
    PULL = 'pull'
    RELEASE = 'release'
    RETRACT = 'retract'
    CENTER = 'center'
    REACH = 'reach'
    SWEEP = 'sweep'
    RETURN = 'return'
    FAILED = 'failed'
    DONE = 'done'


class CabinetPolicy:
    """Reach a raised handle, close the jaws and sweep out around its hinge."""
    def __init__(self, inset=.018, turn=.75, standoff=.55, radius=.33, push_depth=.07):
        if not .0 <= inset <= .035 or not .0 <= turn <= 1 or not .4 < standoff < .7 or not .2 < radius < .55:
            raise ValueError('invalid cabinet controller settings')
        if not .03 <= push_depth < .3:
            raise ValueError('invalid push depth')
        self.controller = NativeController(max_command=.65)
        self.inset = inset
        self.turn = turn
        self.standoff = standoff
        self.radius = radius
        self.push_depth = push_depth
        self.reset()

    @property
    def skill(self):
        return self

    def reset(self):
        self.bars = []
        self.error = self.origin = None
        self._diag = {}
        self._enter(Phase.OBSERVE)

    def _enter(self, stage):
        self.count = 0
        self.recent = []
        self.stage = stage

    def diagnostics(self):
        return dict(self._diag)

    def _fail(self, state, reason):
        self.error = reason
        self._diag['reason'] = reason
        self._enter(Phase.FAILED)
        return self.controller.action(state, None, False)

    def _sweep(self, state, eef, handle, side):
        # Back completely clear of the panel before moving across its free
        # edge. Then reach inside the opening and push on the inner face.
        pos = eef - handle
        self.recent = (self.recent + [pos])[-10:]
        stalled = len(self.recent) == 10 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .014
        far = max(self.radius + .14, .55)
        inside = -.117*side
        goal = np.array([self.standoff, 0., max(.525, handle[2])])
        backing = self.stage == Phase.RETRACT
        if backing:
            target = np.array([-far, pos[1]])
            goal = eef.copy()
            goal[0] = min(goal[0], .42)
            if pos[0] < -far+.025 or stalled:
                self._enter(Phase.CENTER)
        elif self.stage == Phase.CENTER:
            target = np.array([-far, inside])
            if abs(pos[1] - inside) < .025 or stalled:
                self._enter(Phase.REACH)
        elif self.stage == Phase.REACH:
            target = np.array([-self.push_depth, inside])
            if pos[0] > -self.push_depth-.025 or stalled:
                self._enter(Phase.SWEEP)
        elif self.stage == Phase.SWEEP:
            target = np.array([-self.push_depth, side*.57])
            if side*pos[1] > .54 or stalled:
                self._enter(Phase.RETURN)
        else:
            target = np.array([-self.push_depth, 0.])
            if abs(pos[1]) < .04 or stalled:
                self.bars.pop(0)
                self._enter(Phase.ALIGN if self.bars else Phase.DONE)
        if not backing:
            self.controller.desired_rotation = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])
        velocity = np.where(np.abs(target-pos[:2]) > .018, np.sign(target-pos[:2]) *
                            np.clip(6*np.abs(target-pos[:2]), .35, .75), 0.)
        # At the hinge limit the wrist can be pinned on the inside of a
        # panel. Stop dragging it sideways as soon as this becomes visible.
        if self.stage == Phase.SWEEP and -side*eef[1] > .24:
            velocity[1] = 0.
            if stalled or -side*eef[1] > .30:
                self._enter(Phase.RETURN)
        self._diag.update(stage_after=self.stage.value, goal_position_base=goal.tolist(),
                          stalled=bool(stalled), offset=pos.tolist(), target=target.tolist())
        action = self.controller.action(state, goal, not backing)
        action[0, 7:9] = velocity
        return action

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        eef = hand.position
        gap = float(abs(state[14] - state[15]))
        self._diag = dict(stage_before=self.stage.value, eef_position_base=eef.tolist(), gripper_gap=gap)
        if self.stage in (Phase.DONE, Phase.FAILED):
            return self.controller.action(state, None, False)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._fail(state, 'missing_cabinet_instruction_or_depth')
            multiple = 'doors' in observation['command'].lower()
            bars = handles(cloud(observation['depth']), multiple)
            if not bars:
                return self._fail(state, 'missing_cabinet_handles')
            self.origin = base
            self.single = not multiple
            for i, bar in enumerate(bars):
                side = (1 if i == 0 else -1) if multiple else (-1 if bar[1] > 0 else 1)
                self.bars.append((base.transform(bar), side))
            self._diag['perception'] = 'accepted'
            self._enter(Phase.ALIGN)
        self.count += 1
        if self.count > 135:
            return self._fail(state, 'stage_timeout')
        world, side = self.bars[0]
        handle = base.inverse_transform(world)
        if self.single and self.stage == Phase.CENTER and self.count == 1 and observation.get('depth') is not None:
            side = opening_side(cloud(observation['depth']), handle, side)
            self.bars[0] = (world, side)
        self._diag.update(handle_base=handle.tolist(), side=side, remaining=len(self.bars))
        if self.stage in (Phase.RETRACT, Phase.CENTER, Phase.REACH, Phase.SWEEP, Phase.RETURN):
            return self._sweep(state, eef, handle, side)
        self.recent = (self.recent + [eef])[-9:]
        stalled = len(self.recent) == 9 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .005
        if self.stage == Phase.ALIGN:
            # Bring the handle inside the arm's workspace using base and torso.
            err = handle - [self.standoff, 0., .65]
            action = self.controller.action(state, None, False)
            action[0, 7:9] = np.clip(10 * err[:2], -.6, .6)
            action[0, 10] = np.clip(10 * err[2], 0., .5)
            if self.count > 15 and ((np.linalg.norm(err[:2]) < .05 and err[2] < .035) or self.count > 55):
                self._enter(Phase.APPROACH)
            return action
        goal = handle.copy()
        goal[0] += self.inset
        goal[2] = max(.535, goal[2])
        closed = self.stage in (Phase.GRIP, Phase.PULL)
        yaw, back = 0., 0.
        if self.stage == Phase.APPROACH:
            goal[0] -= .11
            if np.linalg.norm(goal - eef) < .018:
                self._enter(Phase.INSERT)
        elif self.stage == Phase.INSERT:
            if np.linalg.norm(goal - eef) < .005 or (stalled and eef[0] >= handle[0] - .009):
                self._enter(Phase.GRIP)
        elif self.stage == Phase.GRIP:
            if self.count >= 15:
                self.start = base.transform(eef)
                self._enter(Phase.PULL)
        elif self.stage == Phase.PULL:
            # Infer opening angle from hand travel relative to the initial
            # handle. The arc keeps pulling outward as the door swings.
            delta = self.origin.rotation.T @ (base.transform(eef) - self.start)
            radius = self.radius
            angle = np.arctan2(max(-delta[0], 0.), max(.001, radius - side*delta[1]))
            ahead = min(angle + .105, 1.60)
            offset = np.array([-radius*np.sin(ahead), side*radius*(1 - np.cos(ahead)), 0.])
            goal = base.inverse_transform(self.start + self.origin.rotation @ offset)
            yaw = -side * self.turn * angle
            back = -.42 if eef[0] < self.standoff - .045 else 0.
            self._diag['angle'] = float(angle)
            if angle > 1.15 or self.count > 80 or (gap < .004 and self.count > 10):
                self.release = base.transform(eef)
                self.release_yaw = yaw
                self._enter(Phase.RELEASE)
        elif self.stage == Phase.RELEASE:
            goal = base.inverse_transform(self.release)
            yaw = self.release_yaw
            if gap > .055 or self.count > 15:
                self._enter(Phase.RETRACT)
        c, s = np.cos(yaw), np.sin(yaw)
        self.controller.desired_rotation = np.array([[0., s, c], [0., -c, s], [1., 0., 0.]])
        self._diag.update(stage_after=self.stage.value, goal_position_base=goal.tolist(),
                          stalled=bool(stalled))
        action = self.controller.action(state, goal, closed)
        action[0, 7] = back
        return action
