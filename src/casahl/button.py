"""Press an appliance control using a depth-fitted face and visible keypad."""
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
    return ('microwave' in words and not words & {'off', 'stop', 'cancel', 'open', 'close'}
            and ('start' in words or {'turn', 'on'} <= words))


@dataclass(frozen=True)
class Panel:
    corner: np.ndarray  # lower right edge of the observed face
    span: float        # horizontal distance from edge to pull
    marker: np.ndarray | None = None
    start: np.ndarray | None = None


def observe_panel(points, rgb=None):
    """Find a frontal panel with a raised vertical pull beside the keypad.

    Use the right camera, which sees the keypad past the arm. The panel can
    occupy its own depth plane or share one with the door of the appliance.
    """
    p = points[1]
    x, y, z = p.transpose(2, 0, 1)
    area = (x > .15) & (x < .72) & (y > -.65) & (y < .05) & (z > .27) & (z < 1.25)
    counts = np.bincount(np.rint(x[area] * 500).astype(int))
    candidates = []
    for k in np.argsort(counts)[::-1]:
        if counts[k] < 450:
            break
        mask = area & (np.abs(x - k / 500) < .0016)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        for label, (_, _, w, h, n) in enumerate(stats[1:], 1):
            if n < 600 or h < 30 or w < 18 or n < w * h * .25:
                continue
            surface = p[labels == label]
            lo, hi = np.percentile(surface, [.5, 99.5], axis=0)
            _, width, height = hi - lo
            # A component clipped at our lateral search limit has no observed
            # right edge. It may be the cupboard beside the microwave.
            if not (.09 < width < .68 and .18 < height < .49 and -.64 < lo[1] < -.135):
                continue
            front = np.median(surface[:, 0])
            strip = p[(x > front - .09) & (x < front - .015) & (y > lo[1] + .105) &
                      (y < lo[1] + .275) & (z > lo[2] + .012) & (z < hi[2])]
            if len(strip) < 100:
                continue
            hist, edges = np.histogram(strip[:, 1], np.arange(lo[1] + .095, lo[1] + .29, .025))
            handle = edges[hist.argmax()] + .0125
            bar = strip[np.abs(strip[:, 1] - handle) < .035]
            extent = np.ptp(bar[:, 2])
            if extent < .10:
                continue
            score = len(bar) * extent / height * min(1., n / 2200)
            corner = np.array([front, lo[1], lo[2]])
            candidates.append((score, corner, float(handle - lo[1])))
    if not candidates:
        return None
    _, corner, span = max(candidates, key=lambda item: item[0])
    marker = start = None
    if rgb is not None:
        # A red cancel key often identifies the row and the opposite key
        # marks start. Ignore colored trim and large red surface patches.
        r, g, b = np.asarray(rgb[2], float).transpose(2, 0, 1)
        dx, dy, dz = (p - corner).transpose(2, 0, 1)
        keypad = ((np.abs(dx) < .002) & (dy > .012) & (dy < .80 * span) &
                  (dz > .014) & (dz < .15))

        def key(mask):
            colored = p[keypad & mask]
            if 2 <= len(colored) <= 36 and np.max(np.ptp(colored, axis=0)) < .04:
                return np.median(colored, axis=0) - corner
            return None

        marker = key(r - np.maximum(g, b) > 10)
        start = key(np.maximum(g, b) - r > 7)
    return Panel(corner, span, marker, start)


class Phase(str, Enum):
    OBSERVE = 'observe'
    ALIGN = 'align'
    APPROACH = 'approach'
    PRESS = 'press'
    RETRACT = 'retract'
    DONE = 'done'
    FAILED = 'failed'


class ButtonPolicy:
    """Align the body, point closed fingers normal to the panel and press.

    The start key is often a printed region flush with the panel. Search a
    bounded neighborhood of the lower function row, retracting between taps.
    """
    def __init__(self, tilt=60., column=.24, row=.055, standoff=.60, open_hand=False, retreat=.19,
                 pressure=.035):
        if not (30 <= tilt <= 90 and .1 <= column <= .75 and .01 <= row <= .18
                and .40 <= standoff <= .70 and .06 <= retreat <= .23 and .01 <= pressure <= .06):
            raise ValueError('invalid button approach')
        self.column, self.row, self.standoff = column, row, standoff
        self.retreat = retreat
        self.open_hand = open_hand
        self.pressure = pressure
        c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
        self.controller = NativeController(max_command=.78)
        self.controller.desired_rotation = np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]])
        self.reset()

    @property
    def skill(self):
        return self

    def reset(self):
        self.error = None
        self.targets = []
        self.attempt = 0
        self._diag = {}
        self._enter(Phase.OBSERVE)

    def _enter(self, phase):
        self.stage, self.steps, self.recent = phase, 0, []

    def diagnostics(self):
        return dict(self._diag)

    def _fail(self, state, error):
        self.error = error
        self._diag['reason'] = error
        self._enter(Phase.FAILED)
        return self.controller.action(state, None, False)

    def _targets(self, panel):
        span = panel.span
        if panel.start is not None:
            _, lateral, height = panel.start
            columns = [lateral / span]
        elif panel.marker is not None:
            _, lateral, height = panel.marker
            col = lateral / span
            if .36 < col < .44:
                # A single central key can be paired vertically below a dial.
                height = max(height - .052, .03)
                columns = [col]
            else:
                column = col + .37 if col < .4 else col - .37
                columns = [np.clip(column, .15, .66)]
        else:
            height = self.row
            columns = [self.column, .54 if self.column < .4 else .24]
        offsets = (0., -.023, .025, .053, -.051)
        for dz in offsets:
            if .012 <= height + dz < .16:
                for column in columns:
                    yield panel.corner + [0., column * span, height + dz]

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        eef = hand.position
        self._diag = dict(stage_before=self.stage.value, eef_position_base=eef.tolist())
        if self.stage in (Phase.DONE, Phase.FAILED):
            return self.controller.action(state, None, False)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._fail(state, 'missing_instruction_or_depth')
            panel = observe_panel(cloud(observation['depth']), observation.get('rgb'))
            if panel is None:
                return self._fail(state, 'missing_button_panel')
            self.targets = [base.transform(p) for p in self._targets(panel)]
            self._diag.update(perception='accepted', corner_base=panel.corner.tolist(), span=panel.span,
                              marker=panel.marker is not None, start=panel.start is not None)
            self._enter(Phase.ALIGN)
        self.steps += 1
        target = base.inverse_transform(self.targets[self.attempt])
        self._diag.update(button_base=target.tolist(), attempt=self.attempt)
        if self.steps > 75:
            return self._fail(state, 'stage_timeout')
        if self.stage == Phase.ALIGN:
            delta = target[:2] - [self.standoff, -.065]
            action = self.controller.action(state, None, not self.open_hand)
            if np.linalg.norm(delta) > .06:
                action[0, 7:9] = np.clip(delta * 9, -.68, .68)
            if target[2] > .50:
                action[0, 10] = np.clip(8 * (target[2] - .46), 0., .65)
            if (np.linalg.norm(delta) <= .06 and target[2] <= .50) or self.steps >= 38:
                action[0, 7:11] = 0.
                self._enter(Phase.APPROACH)
            return action

        # Contact can roll the mobile base backward. Estimate motion relative
        # to the target instead of interpreting arm extension as progress.
        self.recent = (self.recent + [eef - target])[-5:]
        stalled = len(self.recent) == 5 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .004
        goal = target.copy()
        if self.stage == Phase.APPROACH:
            goal[0] -= .075
            if np.linalg.norm(eef - goal) < .016 or (stalled and np.linalg.norm(eef - goal) < .057):
                self._enter(Phase.PRESS)
        elif self.stage == Phase.PRESS:
            goal[0] += self.pressure
            if self.steps >= 6 and (stalled or eef[0] > target[0] + .014 or self.steps >= 20):
                self._enter(Phase.RETRACT)
        elif self.stage == Phase.RETRACT:
            goal[0] -= self.retreat
            if eef[0] < target[0] - self.retreat + .016 or (stalled and eef[0] < target[0] - .09):
                if self.attempt + 1 == len(self.targets):
                    self._enter(Phase.DONE)
                else:
                    self.attempt += 1
                    self._enter(Phase.APPROACH)
        self._diag.update(stage_after=self.stage.value, goal_position_base=goal.tolist(),
                          stalled=bool(stalled), finger_axis=hand.rotation[:, 2].tolist())
        return self.controller.action(state, goal, not self.open_hand)
