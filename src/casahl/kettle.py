"""Find and depress a radial power lever below a kettle handle."""
from dataclasses import dataclass
from enum import Enum
import re

import numpy as np

from .controller import NativeController
from .depth import _plane, cloud, tabletop_components
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return ('kettle' in words and not words & {'off', 'stop', 'lift', 'pour'} and
            ('start' in words or {'turn', 'on'} <= words or {'press', 'lever'} <= words))


@dataclass(frozen=True)
class Switch:
    center: np.ndarray
    radius: float
    tip: np.ndarray

    @property
    def radial(self):
        d = self.tip[:2] - self.center[:2]
        return d / np.linalg.norm(d)


def observe_switch(points):
    """Fit the low cylindrical rim, then find a thin shelf below the handle."""
    xyz = points.reshape(-1, 3)
    x, y, _ = xyz.T
    work = xyz[(x > .17) & (x < .75) & (np.abs(y) < .4)]
    surface = _plane(work, .10, .35)
    if surface is None:
        return None
    table = float(np.median(surface[:, 2]))
    candidates = []
    for p in tabletop_components(xyz, table):
        h = p[:, 2] - table
        rim = p[h < .024, :2].astype(float)
        if h.max() < .14 or len(rim) < 20:
            continue
        # Circle through the visible arc. Reject narrow fragments and boxes.
        a = np.column_stack((2 * rim, np.ones(len(rim))))
        coeff = np.linalg.lstsq(a, (rim ** 2).sum(axis=1), rcond=None)[0]
        center = coeff[:2]
        radius = np.median(np.linalg.norm(rim - center, axis=1))
        distance = np.linalg.norm(p[:, :2] - center, axis=1)
        if not (.04 < radius < .11 and np.ptp(rim, axis=0).max() > 1.3 * radius):
            continue
        if np.median(np.abs(distance[h < .024] - radius)) > .004:
            continue
        outside = (distance > radius + .017) & (distance < radius + .09)
        low = outside & (h > .018) & (h < .076)
        if low.sum() < 4:
            continue
        # A curved handle may reach almost to the switch. Use the densest
        # narrow horizontal slice rather than the mean height of the branch.
        levels = np.rint(h[low] * 1000).astype(int)
        peak = np.argmax(np.convolve(np.bincount(levels), np.ones(9), mode='same'))
        paddle = low & (np.abs(h - peak / 1000) < .008)
        if paddle.sum() < 4:
            continue
        d = np.median(p[paddle, :2], axis=0) - center
        if np.linalg.norm(d) < radius + .01:
            continue
        axis = d / np.linalg.norm(d)
        extension = (p[:, :2] - center) @ axis
        lateral = (p[:, :2] - center) @ np.array([-axis[1], axis[0]])
        handle = outside & (h > .09) & (h < .19) & (extension > radius) & (np.abs(lateral) < .03)
        if handle.sum() < 10 or np.ptp(lateral[paddle]) > .05:
            continue
        tip_xy = center + axis * np.percentile(extension[paddle], 98)
        tip = np.r_[tip_xy, np.percentile(p[paddle, 2], 90)]
        candidates.append((paddle.sum(), Switch(np.r_[center, table], float(radius), tip)))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


class Phase(str, Enum):
    OBSERVE = 'observe'
    ALIGN = 'align'
    CLEAR = 'clear'
    LOWER = 'lower'
    INSERT = 'insert'
    PRESS = 'press'
    RETRACT = 'retract'
    DONE = 'done'
    FAILED = 'failed'


class KettlePolicy:
    """Enter the gap below the handle from the side, then press toward the counter."""
    def __init__(self, tilt=45., inset=-.004, clearance=.014, standoff=.52, inward=35.):
        if not (45 <= tilt <= 90 and -.02 <= inset <= .025 and
                .005 <= clearance <= .05 and .42 <= standoff <= .67 and 0 <= inward <= 90):
            raise ValueError('invalid kettle approach geometry')
        self.inset, self.clearance, self.standoff = inset, clearance, standoff
        self.inward = np.deg2rad(inward)
        c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
        self.pitch = np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]])
        self.controller = NativeController(max_command=.75)
        self.reset()

    @property
    def skill(self):
        return self

    def _enter(self, phase):
        self.stage, self.steps, self.recent = phase, 0, []

    def reset(self):
        self.error = self.target_world = self.direction_world = None
        self._diag = {}
        self._enter(Phase.OBSERVE)

    def diagnostics(self):
        return dict(self._diag)

    def _stop(self, state, error):
        self.error = error
        self._diag['reason'] = error
        self._enter(Phase.FAILED)
        return self.controller.action(state, None, False)

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        eef = hand.position
        self._diag = dict(stage_before=self.stage.value, eef_position_base=eef.tolist())
        if self.stage in (Phase.DONE, Phase.FAILED):
            return self.controller.action(state, None, False)
        if self.stage == Phase.OBSERVE:
            if not supports(observation['command']) or observation.get('depth') is None:
                return self._stop(state, 'missing_kettle_instruction_or_depth')
            switch = observe_switch(cloud(observation['depth']))
            if switch is None:
                return self._stop(state, 'missing_kettle_switch')
            radial = switch.radial
            tangent = np.array([-radial[1], radial[0], 0.])
            if tangent[0] < 0:
                tangent = -tangent
            target = switch.tip - self.inset * np.r_[radial, 0.]
            self.target_world = base.transform(target)
            # Angle the palm away from the kettle while keeping the fingertips
            # under the handle. A purely radial entry points at the vessel.
            entry = np.cos(self.inward) * tangent - np.sin(self.inward) * np.r_[radial, 0.]
            self.direction_world = base.rotation @ entry
            self._diag.update(perception='accepted', center_base=switch.center.tolist(),
                              radius=switch.radius, tip_base=switch.tip.tolist())
            self._enter(Phase.ALIGN)
        self.steps += 1
        target = base.inverse_transform(self.target_world)
        entry = base.rotation.T @ self.direction_world
        x, y = entry[:2] / np.linalg.norm(entry[:2])
        self.controller.desired_rotation = np.array([[x, -y, 0.], [y, x, 0.], [0., 0., 1.]]) @ self.pitch
        self._diag.update(target_base=target.tolist(), entry=entry.tolist())
        if self.steps > 65:
            return self._stop(state, 'stage_timeout')
        if self.stage == Phase.ALIGN:
            delta = target[:2] - [self.standoff, .13 * y - .045]
            action = self.controller.action(state, None, True)
            if np.linalg.norm(delta) < .035 or self.steps >= 28:
                self._enter(Phase.CLEAR)
            else:
                action[0, 7:9] = np.clip(delta * 8., -.65, .65)
            return action

        self.recent = (self.recent + [eef - target])[-6:]
        stalled = len(self.recent) == 6 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .003
        goal = target.copy()
        if self.stage == Phase.CLEAR:
            goal -= .115 * entry
            goal[2] += .10
            if np.linalg.norm(eef - goal) < .035 or self.steps >= 40:
                self._enter(Phase.LOWER)
        elif self.stage == Phase.LOWER:
            goal -= .071 * entry
            goal[2] += self.clearance
            if np.linalg.norm(eef - goal) < .014 or (stalled and np.linalg.norm(eef - goal) < .035):
                self._enter(Phase.INSERT)
        elif self.stage == Phase.INSERT:
            goal[2] += self.clearance
            delta = goal - eef
            # Contact may arrest the fingers before the gripper site reaches
            # the lever. Only follow through when already at switch height.
            touching = (np.linalg.norm(delta[:2]) < .045 and abs(delta[2]) < .018
                        and (stalled or self.steps >= 14))
            if np.linalg.norm(delta) < .009 or touching:
                self._enter(Phase.PRESS)
        elif self.stage == Phase.PRESS:
            goal[2] -= .028
            if self.steps >= 6 and (stalled or eef[2] < target[2] - .015 or self.steps >= 19):
                self._enter(Phase.RETRACT)
        elif self.stage == Phase.RETRACT:
            goal -= .125 * entry
            goal[2] += self.clearance
            if np.dot(target - eef, entry) > .105:
                self._enter(Phase.DONE)
        self._diag.update(stage_after=self.stage.value, goal_position_base=goal.tolist(),
                          stalled=bool(stalled), finger_axis=hand.rotation[:, 2].tolist())
        return self.controller.action(state, goal, True)
