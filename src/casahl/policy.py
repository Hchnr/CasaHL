"""A closed-loop, observation-driven pick-and-place skill.

This controller emits metric Cartesian goals, not RoboCasa actions. A calibrated
adapter and a perception system are required before it can control an environment.
"""
from dataclasses import dataclass
from enum import Enum
import numpy as np


class Stage(str, Enum):
    APPROACH = "approach"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    RETRACT = "retract"
    RAISE = "raise"
    INSERT = "insert"
    TRANSPORT = "transport"
    PLACE = "place"
    RELEASE = "release"
    RETREAT = "retreat"
    DONE = "done"
    FAILED = "failed"


def vector(value, name):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite three-dimensional vector")
    return arr


@dataclass(frozen=True)
class SceneState:
    """Estimated positions in a common metric frame; None means unavailable."""
    end_effector: np.ndarray
    object_position: np.ndarray | None
    target_position: np.ndarray | None
    holding: bool | None
    orientation_ready: bool = True
    base_height: float = 0.0


@dataclass(frozen=True)
class Goal:
    position: np.ndarray | None
    gripper_closed: bool
    stage: Stage
    reason: str | None = None
    torso: float = 0.0


@dataclass(frozen=True)
class PolicyConfig:
    clearance: float = 0.15
    position_tolerance: float = 0.025
    max_stage_steps: int = 100
    max_missing_steps: int = 10
    max_retries: int = 1

    def __post_init__(self):
        if not (np.isfinite(self.clearance) and self.clearance > 0 and np.isfinite(self.position_tolerance) and self.position_tolerance > 0):
            raise ValueError("clearance and position_tolerance must be finite and positive")
        if self.max_stage_steps < 1 or self.max_missing_steps < 0 or self.max_retries < 0:
            raise ValueError("invalid step or retry limit")


class PickPlacePolicy:
    def __init__(self, config=PolicyConfig()):
        self.config = config
        self.reset()

    def reset(self):
        self.stage = Stage.APPROACH
        self.stage_steps = 0
        self.missing_steps = 0
        self.retries = 0
        self.reason = None
        self._lift_height = None
        self._upper = False
        self._approach_x = None
        self._release_position = None
        self._insert_progress = []
        self._descent_heights = []
        self._contact_height = None

    def _transition(self, stage):
        self.stage, self.stage_steps = stage, 0
        if stage == Stage.DESCEND:
            self._descent_heights.clear()
            self._contact_height = None

    def _fail(self, reason):
        self.reason = reason
        self._transition(Stage.FAILED)
        return Goal(None, False, self.stage, reason)

    def act(self, state: SceneState) -> Goal:
        if self.stage in (Stage.DONE, Stage.FAILED):
            return Goal(None, False, self.stage, self.reason)
        eef = vector(state.end_effector, "end_effector")
        # Require current estimates throughout execution, including after release.
        carrying = self.stage in (Stage.RETRACT, Stage.RAISE, Stage.INSERT, Stage.LIFT, Stage.TRANSPORT, Stage.PLACE)
        if state.object_position is None or state.target_position is None or ((carrying or self.stage in (Stage.GRASP, Stage.RELEASE)) and state.holding is None):
            self.missing_steps += 1
            if self.missing_steps > self.config.max_missing_steps:
                return self._fail("missing_observation")
            return Goal(eef.copy(), carrying or self.stage == Stage.GRASP, self.stage, "waiting_for_observation")
        self.missing_steps = 0
        obj = vector(state.object_position, "object_position")
        target = vector(state.target_position, "target_position")
        self.stage_steps += 1
        if self.stage_steps > self.config.max_stage_steps:
            if self.stage == Stage.GRASP and self.retries < self.config.max_retries:
                self.retries += 1
                self._transition(Stage.APPROACH)
            else:
                return self._fail("stage_timeout")
        up = np.array([0., 0., self.config.clearance])
        near = lambda p: state.orientation_ready and np.linalg.norm(eef - p) <= self.config.position_tolerance
        stage = self.stage
        torso = 0.0
        if stage == Stage.APPROACH:
            pos, closed = obj + up, False
            if target[2] - obj[2] > 2 * self.config.clearance + .05:
                # Lower the wrist on the near side of the shelf first.
                pos[2] = obj[2] + min(self.config.clearance, .045)
                if eef[2] > pos[2] + self.config.position_tolerance:
                    pos[0] = min(eef[0], obj[0])
                    return Goal(pos, closed, stage)
            if near(pos): self._transition(Stage.DESCEND)
        elif stage == Stage.DESCEND:
            pos, closed = obj.copy(), False
            # A tall or irregular object can stop the open fingers above
            # the stereo center. Only try closing when centered on it.
            self._descent_heights = (self._descent_heights + [float(eef[2])])[-10:]
            contact = (len(self._descent_heights) == 10
                       and np.ptp(self._descent_heights) < .002
                       and np.linalg.norm(eef[:2] - obj[:2]) < .025
                       and .0 < eef[2] - obj[2] < .085 and state.orientation_ready)
            if contact:
                self._contact_height = float(eef[2])
                pos[2] = self._contact_height
            if near(pos): self._transition(Stage.GRASP)
        elif stage == Stage.GRASP:
            pos, closed = obj.copy(), True
            if self._contact_height is not None:
                pos[2] = self._contact_height
            if state.holding:
                self._upper = target[2] - obj[2] > 2 * self.config.clearance + .05
                if self._upper:
                    # The overhead cabinet blocks a direct upward diagonal.
                    # Retract under the lip, then lift the torso and arm outside it.
                    self._approach_x = float(np.clip(target[0] - .4, .21, .25))
                    self._torso_top = state.base_height + .33
                    self._insert_z = float(np.clip(target[2] - .1, .68, .78))
                self._transition(Stage.LIFT)
        elif stage == Stage.LIFT:
            if not state.holding: return self._fail("object_dropped")
            pos, closed = obj + up, True
            # The object moves with the hand: compare against a fixed lift height.
            if self._lift_height is None:
                # Clear the counter before retracting under an overhead shelf.
                distance = min(self.config.clearance, .034) if self._upper else self.config.clearance
                self._lift_height = eef[2] + distance
            pos = np.array([eef[0], eef[1], self._lift_height])
            if eef[2] >= self._lift_height - self.config.position_tolerance:
                self._lift_height = None
                self._transition(Stage.RETRACT if self._upper else Stage.TRANSPORT)
        elif stage in (Stage.RETRACT, Stage.RAISE, Stage.INSERT):
            if not state.holding: return self._fail("object_dropped")
            closed = True
            lateral = float(np.clip(target[1], -.15, .15))
            if stage == Stage.RETRACT:
                pos = np.array([self._approach_x, eef[1], eef[2]])
                if eef[0] <= pos[0] + self.config.position_tolerance:
                    self._transition(Stage.RAISE)
            elif stage == Stage.RAISE:
                torso = float(np.clip((self._torso_top - state.base_height) / .05, 0., .5))
                pos = np.array([self._approach_x + .06, lateral, self._insert_z])
                if near(pos) and self._torso_top - state.base_height < .025:
                    self._transition(Stage.INSERT)
            else:
                pos = np.array([np.clip(target[0], .50, .71), lateral, self._insert_z])
                # A vertical grasp may reach the cabinet frame before its depth
                # target. Detect the reach limit from the measured hand motion.
                self._insert_progress = (self._insert_progress + [float(eef[0])])[-12:]
                stalled = (self.stage_steps >= 35 and np.ptp(self._insert_progress) < .005
                           and eef[0] > self._approach_x + .08 and eef[2] > target[2])
                if near(pos) or stalled:
                    self._release_position = eef.copy()
                    self._transition(Stage.RELEASE)
        elif stage == Stage.TRANSPORT:
            if not state.holding: return self._fail("object_dropped")
            pos, closed = target + up, True
            if near(pos): self._transition(Stage.PLACE)
        elif stage == Stage.PLACE:
            if not state.holding: return self._fail("object_dropped")
            pos, closed = target, True
            if near(pos): self._transition(Stage.RELEASE)
        elif stage == Stage.RELEASE:
            pos, closed = self._release_position if self._upper else target, False
            if not state.holding: self._transition(Stage.RETREAT)
        else:
            pos, closed = target + up, False
            if self._upper:
                pos = self._release_position.copy()
                pos[0] = self._approach_x
            if near(pos): self._transition(Stage.DONE)
        return Goal(pos.copy(), closed, stage, torso=torso)
