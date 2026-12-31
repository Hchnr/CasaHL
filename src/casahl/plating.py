"""Plate a thin toasted item from a slot using two side views."""
import re

import cv2
import numpy as np

from .controller import NativeController
from .depth import _plane, cloud
from .geometry import state16_poses
from .policy import Stage


def supports(command):
    words = set(re.findall(r'[a-z]+', command.lower()))
    return 'plate' in words and bool(words & {'toasted', 'toaster', 'toast'})


def find_food_and_plate(points, colors):
    """Fit a narrow vertical crust above a circular low platter."""
    x, y, z = points.T
    center = (x > .18) & (x < .76) & (np.abs(y) < .36)
    counter = _plane(points[center], .10, .34)
    if counter is None:
        return None
    level = np.median(counter[:, 2])
    # The plate is a raised disk. A fitted circle can tolerate a hidden rim.
    rims = points[center & (z > level + .005) & (z < level + .035) & (x < .52)]
    footprint = np.zeros((150, 200), np.float32)
    uv = np.rint(rims[:, :2] * 200).astype(int) + [0, 100]
    footprint[tuple(uv.T)] = 1
    # Match the annulus against the cloud instead of requiring a free
    # perimeter. The rim and appliance feet can touch in projection.
    candidates = []
    for r in range(16, 30, 2):
        mask = np.zeros((2*r+5, 2*r+5), np.float32)
        cv2.circle(mask, (r+2, r+2), r, 1, 4)
        weights = cv2.filter2D(footprint, -1, mask, borderType=cv2.BORDER_CONSTANT) / mask.sum()
        peak = np.unravel_index(weights[:84].argmax(), weights[:84].shape)
        candidates.append((weights[peak], peak[0] / 200, (peak[1] - 100) / 200))
    score, px, py = max(candidates)
    if score < .08:
        return None
    plate = np.array([px, py, level + .022])
    h, s, v = cv2.cvtColor(colors.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)[:, 0].T
    crust = points[center & (x > px + .065) & (z > level + .17) & (z < level + .31)
                   & (h > 5) & (h < 26) & (s > 85) & (v > 45)]
    if len(crust) < 12:
        return None
    lateral = np.rint((crust[:, 1] + 1) * 50).astype(int)
    peak = np.bincount(lateral).argmax() / 50 - 1
    edge = crust[np.abs(crust[:, 1] - peak) < .024]
    if len(edge) < 10:
        return None
    low, high = np.percentile(edge, [3, 97], axis=0)
    if not .035 < high[0] - low[0] < .18 or high[1] - low[1] > .04:
        return None
    return np.r_[(low[:2] + high[:2]) / 2, high[2]], plate


class PlatingPolicy:
    def __init__(self, pinch=.010, reach=.54, lift=.09, tilt=49., drop=.177, retreat=.36,
                 offset=.021, pivot=18.):
        self.drop, self.retreat, self.offset = drop, retreat, offset
        self.pinch, self.reach, self.lift = pinch, reach, lift
        self.controller = NativeController(max_command=.65)
        self.tilt, self.pivot = tilt, pivot
        self.reset()

    def _orient(self, tilt):
        angle = np.deg2rad(tilt)
        c, s = np.cos(angle), np.sin(angle)
        self.controller.desired_rotation = np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]])

    @property
    def skill(self):
        return self

    def reset(self):
        self._orient(self.tilt)
        self.stage = Stage.APPROACH
        self.count = 0
        self.error = None
        self.food = self.plate = None
        self._diag = {}
        self.recent = []

    def _enter(self, stage):
        self.stage, self.count = stage, 0
        self.recent = []

    def diagnostics(self):
        return dict(self._diag)

    def _fail(self, state, reason):
        self.error = reason
        self._enter(Stage.FAILED)
        return self.controller.action(state, None, False)

    def act(self, observation):
        state = observation['state16']
        base, hand = state16_poses(state)
        eef = hand.position
        self._diag = dict(stage_before=self.stage.value, eef_position_base=eef.tolist())
        if self.stage in (Stage.FAILED, Stage.DONE):
            return self.controller.action(state, None, False)
        if self.food is None:
            if observation.get('depth') is None:
                return self._fail(state, 'missing_depth')
            result = find_food_and_plate(cloud(observation['depth']).reshape(-1, 3),
                                         observation['rgb'][::2].reshape(-1, 3))
            if result is None:
                return self._fail(state, 'no_slice_or_plate')
            food, plate = result
            self.food, self.plate = base.transform(food), base.transform(plate)
            self._diag['perception'] = 'accepted'
        food, plate = base.inverse_transform(self.food), base.inverse_transform(self.plate)
        self.count += 1
        gap = abs(float(state[14] - state[15]))
        self.recent = (self.recent + [eef])[-8:]
        stalled = len(self.recent) == 8 and np.linalg.norm(np.ptp(self.recent, axis=0)) < .003
        self._diag.update(object_position_base=food.tolist(), target_position_base=plate.tolist(),
                          gripper_gap=gap)
        if self.count > 95:
            return self._fail(state, 'stage_timeout')
        if self.stage in (Stage.LIFT, Stage.TRANSPORT, Stage.PLACE) and gap < .003:
            return self._fail(state, 'lost_grip')
        closed = self.stage in (Stage.GRASP, Stage.LIFT, Stage.TRANSPORT, Stage.PLACE)
        forward = torso = 0.
        # Angle the palm out of the cabinet's footprint. Keep the finger
        # closing axis perpendicular to the long direction of the slot.
        goal = food - np.array([self.offset, 0., 0.])
        if self.stage == Stage.APPROACH:
            goal += [-.060, 0., .035]
            if food[0] > self.reach + .02 and self.count < 25:
                forward = .36
            elif np.linalg.norm(goal - eef) < .025 or (stalled and np.linalg.norm(goal - eef) < .06):
                self._enter(Stage.DESCEND)
        elif self.stage == Stage.DESCEND:
            goal[2] -= self.pinch
            if np.linalg.norm(goal - eef) < .01 or (stalled and np.linalg.norm(goal - eef) < .04):
                self.grip = base.transform(eef)
                self._enter(Stage.GRASP)
        elif self.stage == Stage.GRASP:
            goal = base.inverse_transform(self.grip)
            if self.count >= 20:
                self._enter(Stage.LIFT)
        elif self.stage == Stage.LIFT:
            goal = base.inverse_transform(self.grip) + [0, 0, self.lift]
            # Keep the palm clear of overhead cabinets. Limit vertical
            # base travel if a slice is jammed against the toaster rim.
            self._orient(self.tilt + self.pivot * min(1., self.count / 14.))
            if 14 < self.count < 31:
                torso = .55
            if eef[2] >= goal[2] - .015 or (stalled and eef[2] > food[2] + .035):
                self._enter(Stage.TRANSPORT)
        elif self.stage == Stage.TRANSPORT:
            goal = np.r_[plate[:2], food[2] + self.lift - .01]
            if np.linalg.norm(eef[:2] - plate[:2]) < .025:
                self._enter(Stage.PLACE)
        elif self.stage == Stage.PLACE:
            goal = plate + [-.015, 0, self.drop]
            if eef[2] < goal[2] + .02 or (stalled and eef[2] < goal[2] + .065):
                self._enter(Stage.RELEASE)
        elif self.stage == Stage.RELEASE:
            goal = plate + [-.015, 0, self.drop]
            if gap > .055:
                self._enter(Stage.RETREAT)
        else:
            goal = plate + [0, 0, self.retreat]
            if self.count > 5:
                forward = -.45
            if eef[2] > goal[2] - .02:
                self._enter(Stage.DONE)
        self._diag.update(goal_position_base=goal.tolist(), stage_after=self.stage.value)
        action = self.controller.action(state, goal, closed)
        action[0, 7], action[0, 10] = forward, torso
        return action
