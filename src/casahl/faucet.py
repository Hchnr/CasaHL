"""Locate an upright sink lever from public depth and nudge it open."""
from dataclasses import dataclass
from enum import Enum
import re

import cv2
import numpy as np

from .controller import NativeController
from .depth import cloud, _plane
from .geometry import state16_poses


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return (bool(words & {'tap', 'faucet'}) and not words & {'off', 'close', 'stop'} and
            ('open' in words or {'turn', 'on'} <= words))


@dataclass(frozen=True)
class Lever:
    tip: np.ndarray
    pivot: np.ndarray
    post: np.ndarray
    table: float

    @property
    def outward(self):
        return float(np.sign(self.tip[1] - self.post[1]))


def observe_lever(points):
    """Find a tall narrow pipe and a shorter parallel lever sharing a hub."""
    xyz = points.reshape(-1, 3)
    x, y, z = xyz.T
    near = xyz[(x > .17) & (x < .81) & (np.abs(y) < .53)]
    surface = _plane(near, .10, .35)
    if surface is None:
        return None
    table = float(np.median(surface[:, 2]))
    low = xyz[(x > .40) & (x < .96) & (np.abs(y) < .55) &
              (z > table + .012) & (z < table + .170)]
    if len(low) < 60:
        return None
    # Include the base and the lower upright, excluding overhanging spouts.
    cells = np.rint(low[:, :2] * 200).astype(int) + [0, 120]
    grid = np.zeros((210, 240), np.uint8)
    grid[tuple(cells.T)] = 1
    _, image = cv2.connectedComponents(cv2.dilate(grid, np.ones((3, 3), np.uint8)))
    labels = image[tuple(cells.T)]
    candidates = []
    for label in np.unique(labels):
        group = low[labels == label]
        if len(group) < 60:
            continue
        width, span, height = np.ptp(group, axis=0)
        if not (.012 < width < .070 and .035 < span < .155 and height > .102):
            continue
        upper = group[group[:, 2] > table + .127]
        if len(upper) < 5:
            continue
        post = np.median(upper, axis=0)
        side = np.sign(group[:, 1].mean() - post[1])
        lateral = (group[:, 1] - post[1]) * side
        # Keep the extremity of the side branch, separated from the riser.
        branch = group[lateral > max(.022, np.max(lateral) - .026)]
        if len(branch) < 7 or np.ptp(branch[:, 2]) < .032:
            continue
        peak = np.max(branch[:, 2])
        if not table + .067 < peak < table + .166:
            continue
        tip = np.median(branch[branch[:, 2] >= peak - .014], axis=0)
        bridge = group[(lateral > .014) & (lateral < np.max(lateral) - .015)]
        if len(bridge) < 3:
            continue
        pivot = tip.copy()
        pivot[2] = np.median(bridge[:, 2])
        if not .018 < tip[2] - pivot[2] < .128:
            continue
        candidates.append((len(group) / (1 + abs(tip[1])), Lever(tip, pivot, post, table)))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


class Phase(str, Enum):
    OBSERVE = 'observe'
    ALIGN = 'align'
    CLEAR = 'clear'
    APPROACH = 'approach'
    LOWER = 'lower'
    MOVE = 'move'
    RETRACT = 'retract'
    DONE = 'done'
    FAILED = 'failed'


class FaucetPolicy:
    """Center the base, put the closed fingers beside the stem and move across it."""
    def __init__(self, tilt=60., direction='out', gap=.03, standoff=.60, yaw=50., offset=.06):
        if not (0. <= tilt <= 85. and .01 <= gap <= .05 and .50 <= standoff <= .8
                and 0. <= yaw <= 85. and -.20 <= offset <= .26):
            raise ValueError('invalid faucet approach geometry')
        if direction not in ('out', 'pull', 'push'):
            raise ValueError('invalid faucet direction')
        self.direction, self.gap, self.standoff = direction, gap, standoff
        self.yaw, self.offset = yaw, offset
        self.controller = NativeController(max_command=.75)
        c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
        self.approach_rotation = np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]])
        self.reset()

    @property
    def skill(self):
        return self

    def _enter(self, stage):
        self.stage, self.steps, self.recent = stage, 0, []

    def reset(self):
        self.error = self.lever = self.tip_world = None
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
                return self._stop(state, 'missing_faucet_instruction_or_depth')
            self.lever = observe_lever(cloud(observation['depth']))
            if self.lever is None:
                return self._stop(state, 'missing_faucet_lever')
            self._diag.update(perception='accepted', post_base=self.lever.post.tolist(),
                              pivot_base=self.lever.pivot.tolist())
            self.tip_world = base.transform(self.lever.tip)
            # Angle the wrist away from the spout, leaving only the narrow
            # end of the fingers between the lever and the vertical post.
            angle = -self.lever.outward * np.deg2rad(self.yaw)
            c, s = np.cos(angle), np.sin(angle)
            yaw_rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            self.controller.desired_rotation = yaw_rotation @ self.approach_rotation
            self._enter(Phase.ALIGN)
        self.steps += 1
        tip = base.inverse_transform(self.tip_world)
        self._diag.update(tip_base=tip.tolist(), direction=self.direction)
        if self.steps > 70:
            return self._stop(state, 'stage_timeout')
        if self.stage == Phase.ALIGN:
            # Keep the arm on the same side of the spout as the lever.
            offset = tip[:2] - [self.standoff, -self.offset * self.lever.outward]
            action = self.controller.action(state, None, True)
            if np.linalg.norm(offset) <= .045 or self.steps >= 24:
                self._enter(Phase.CLEAR)
            else:
                action[0, 7:9] = np.clip(offset * 8., -.58, .58)
            return action
        if self.direction == 'out':
            axis = np.array([0., self.lever.outward, 0.])
            gap = min(self.gap, abs(self.lever.tip[1] - self.lever.post[1]) * .5)
        else:
            axis = np.array([1. if self.direction == 'push' else -1., 0., 0.])
            gap = self.gap
        radius = self.lever.tip[2] - self.lever.pivot[2]
        goal = tip - gap * axis
        self.recent = (self.recent + [eef - tip])[-7:]
        stalled = len(self.recent) == 7 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .004
        if self.stage == Phase.CLEAR:
            # Lower alongside the spout before entering the narrow gap.
            goal = tip + [-.145, self.lever.outward * .095, .05]
            if np.linalg.norm(eef - goal) < .037 or self.steps > 38:
                self._enter(Phase.APPROACH)
        elif self.stage == Phase.APPROACH:
            goal[2] += .032
            if np.linalg.norm(eef - goal) < .017 or (stalled and np.linalg.norm(eef - goal) < .037):
                self._enter(Phase.LOWER)
        elif self.stage == Phase.LOWER:
            goal[2] -= min(radius * .4, .019)
            if np.linalg.norm(eef - goal) < .012 or (stalled and np.linalg.norm(eef - goal) < .036):
                self._enter(Phase.MOVE)
        elif self.stage == Phase.MOVE:
            # Keep the fingers below the free end as the lever pivots down.
            progress = np.dot(eef - tip, axis)
            travel = np.clip(radius * .77, .032, .083)
            goal = tip + axis * travel
            goal[2] -= min(.020, radius * .38) + .35 * np.clip(progress, 0., travel)
            if progress >= travel - .008 or (stalled and self.steps > 10):
                self._enter(Phase.RETRACT)
        elif self.stage == Phase.RETRACT:
            goal = eef.copy()
            goal[2] = tip[2] + .07
            if eef[2] > tip[2] + .055:
                self._enter(Phase.DONE)
        self._diag.update(stage_after=self.stage.value, goal_position_base=goal.tolist(),
                          stalled=bool(stalled), finger_axis=hand.rotation[:, 2].tolist())
        return self.controller.action(state, goal, True)
