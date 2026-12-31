"""Find a tilted stove knob in RGBD and turn it about the panel normal."""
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
    return {'turn', 'off'} <= words and bool({'burner', 'stove'} & words)


@dataclass(frozen=True)
class Knob:
    tip: np.ndarray
    top: bool
    angle: float
    confidence: float

    @property
    def frame(self):
        # First column points towards the off mark. Positive angles turn
        # clockwise in the view looking along the gripper's approach axis.
        if self.top:
            return np.diag([1., -1., -1.])
        return np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])


def _components(points, top):
    """Group projecting elements in the plane of the control panel."""
    if not len(points):
        return
    uv = points[:, [0 if top else 2, 1]]
    cells = np.rint(uv * 250).astype(int) + [0, 160]
    mask = np.zeros((160, 320), np.uint8)
    mask[tuple(cells.T)] = 1
    _, labels = cv2.connectedComponents(cv2.dilate(mask, np.ones((3, 3), np.uint8)))
    indices = labels[tuple(cells.T)]
    for label in np.unique(indices):
        group = points[indices == label]
        if len(group) < 12:
            continue
        depth = -group[:, 2] if top else group[:, 0]
        if np.ptp(depth) < .004:
            continue
        cap = group[depth < np.min(depth) + .007]
        if len(cap) < 6:
            continue
        plane = cap[:, [0 if top else 2, 1]] * [1, -1]
        width, length = np.ptp(group[:, [0 if top else 2, 1]], axis=0)
        if min(width, length) < .005 or not .021 < max(width, length) < .066:
            continue
        values, axes = np.linalg.eigh(np.cov(plane.T))
        if values[1] < .00003:
            continue
        # Use just the outer ridge for the angle, avoiding the round skirt.
        angle = (np.arctan2(axes[1, 1], axes[0, 1]) + np.pi / 2) % np.pi - np.pi / 2
        confidence = 1 - np.sqrt(max(0., values[0]) / values[1])
        tip = (cap.min(axis=0) + cap.max(axis=0)) * .5
        tip[2 if top else 0] = -depth.min() if top else depth.min()
        yield Knob(tip, top, float(angle), float(confidence))


def observe_knob(points, command):
    """Find a row of knob caps, then rank deviations from the off mark."""
    xyz = points.reshape(-1, 3)
    x, y, z = xyz.T
    candidates = []
    # Freestanding ranges may use a raised back panel above the cooktop.
    for xmin, xmax, zmin, zmax in ((.07, .35, .073, .187), (.55, 1.02, .32, .55)):
        region = (z > zmin) & (z < zmax)
        slab = (x > xmin) & (x < xmax) & (np.abs(y) < .36) & region
        if np.count_nonzero(slab) < 80:
            continue
        panel = np.bincount(np.rint(x[slab] * 1000).astype(int)).argmax() / 1000
        front = xyz[(x < panel - .013) & (x > panel - .060) & (np.abs(y) < .56) &
                    region]
        candidates.extend(_components(front, False))
    top = xyz[(x > .185) & (x < .33) & (np.abs(y) < .56) & (z > .231) & (z < .273)]
    candidates.extend(_components(top, True))
    rows = []
    for k in candidates:
        others = [q for q in candidates if q.top == k.top and
                  np.linalg.norm((k.tip - q.tip)[[0, 2]]) < .023]
        if len(others) >= 2:
            rows.append(others)
    if not rows:
        return None
    row = max(rows, key=lambda r: sum(.5 + q.confidence for q in r))
    row.sort(key=lambda q: q.tip[1])
    words = set(re.findall(r'[a-z]+', command.lower()))
    if 'left' in words:
        row.reverse()
    if 'center' in words or 'middle' in words:
        index = (len(row) - 1) / 2
    else:
        index = 1 if {'rear', 'back'} & words else 0

    def score(pair):
        i, q = pair
        # Other controls can point sideways even when their burner is off.
        deviation = min(abs(q.angle) / .56, 1.)
        return q.confidence * deviation - .23 * abs(i - index)
    return max(enumerate(row), key=score)[1]


class Phase(str, Enum):
    OBSERVE = 'observe'
    ALIGN = 'align'
    APPROACH = 'approach'
    INSERT = 'insert'
    GRIP = 'grip'
    TURN = 'turn'
    DONE = 'done'
    FAILED = 'failed'


def _rotate(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class StovePolicy:
    """Pinch across the ridge, then use wrist feedback to rotate the knob."""
    def __init__(self, inset=.002, standoff=.67, lateral=-.18, approach=.75, lead=.34):
        if not 0. <= approach <= 1. or not 0. <= inset <= .04 or not .05 <= lead <= .5:
            raise ValueError('invalid stove controller settings')
        self.inset, self.approach, self.lead = inset, approach, lead
        self.standoff, self.lateral = standoff, lateral
        self.controller = NativeController(max_command=.69)
        self.reset()

    @property
    def skill(self):
        return self

    def reset(self):
        self.knob = self.tip_world = self.error = None
        self.turn = 0.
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
        self._diag = dict(stage_before=self.stage.value, eef_position_base=hand.position.tolist(),
                          gripper_gap=gap)
        if self.stage in (Phase.DONE, Phase.FAILED):
            return self.controller.action(state, None, False)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._fail(state, 'missing_stove_instruction_or_depth')
            self.knob = observe_knob(cloud(observation['depth']), observation['command'])
            if self.knob is None:
                return self._fail(state, 'no_stove_knob')
            self.tip_world = base.transform(self.knob.tip)
            self._diag['perception'] = 'accepted'
            self._enter(Phase.ALIGN)
        tip = base.inverse_transform(self.tip_world)
        k = self.knob
        self._diag.update(tip_base=tip.tolist(), top=k.top, angle=k.angle, confidence=k.confidence)
        self.steps += 1
        if self.steps > 125:
            return self._fail(state, 'stage_timeout')
        if self.stage == Phase.ALIGN:
            error = tip[:2] - [.47 if k.top else self.standoff, self.lateral]
            action = self.controller.action(state, None, False)
            if np.linalg.norm(error) <= .05 or self.steps > 43:
                self._enter(Phase.APPROACH)
            else:
                action[0, 7:9] = np.clip(error * 10, -.65, .65)
            return action

        normal = k.frame[:, 2]
        goal = tip + normal * self.inset
        # Use the equivalent grasp that leaves room to turn clockwise.
        # A nearly vertical ridge on a lit burner may be upside down.
        short_turn = k.angle < -.2
        angle = k.angle + (np.pi if (short_turn != k.top) else 0.)
        initial = k.frame @ _rotate(angle)
        relative = initial.T @ hand.rotation
        roll = float(np.arctan2(relative[1, 0], relative[0, 0]))
        self.recent = (self.recent + [hand.position - tip])[-8:]
        stalled = len(self.recent) == 8 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .003
        closed = self.stage in (Phase.GRIP, Phase.TURN)
        if self.stage == Phase.APPROACH:
            goal -= normal * .095
            if not k.top and not short_turn:
                # Keep the palm narrow while descending beside the stove.
                initial = k.frame @ _rotate(angle + self.approach * (np.pi / 2 - angle))
            if np.linalg.norm(goal - hand.position) < .021 or (stalled and np.linalg.norm(goal - hand.position) < .068):
                self._enter(Phase.INSERT)
        elif self.stage == Phase.INSERT:
            if np.linalg.norm(goal - hand.position) < .005 or (stalled and np.linalg.norm(hand.position - tip) < .022):
                self._enter(Phase.GRIP)
        elif self.stage == Phase.GRIP:
            if self.steps >= 14:
                self._enter(Phase.TURN)
        elif self.stage == Phase.TURN:
            # A ridge is symmetric modulo pi. Stop at the next upright
            # orientation, allowing a small margin for slip under load.
            limit = min(3.08, (0. if short_turn else np.pi) - k.angle + .34)
            self.turn = min(limit, max(self.turn, roll + self.lead))
            if roll > limit - .055 or self.steps > 95:
                self._enter(Phase.DONE)
        self.controller.desired_rotation = initial @ _rotate(self.turn)
        self._diag.update(goal_position_base=goal.tolist(), stalled=bool(stalled),
                          roll=roll, target_turn=self.turn, stage_after=self.stage.value)
        return self.controller.action(state, goal, closed)
