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


@dataclass(frozen=True)
class Goal:
    position: np.ndarray | None
    gripper_closed: bool
    stage: Stage
    reason: str | None = None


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

    def _transition(self, stage):
        self.stage, self.stage_steps = stage, 0

    def _fail(self, reason):
        self.reason = reason
        self._transition(Stage.FAILED)
        return Goal(None, False, self.stage, reason)

    def act(self, state: SceneState) -> Goal:
        if self.stage in (Stage.DONE, Stage.FAILED):
            return Goal(None, False, self.stage, self.reason)
        eef = vector(state.end_effector, "end_effector")
        # Require current estimates throughout execution, including after release.
        if state.object_position is None or state.target_position is None or (self.stage in (Stage.GRASP, Stage.LIFT, Stage.TRANSPORT, Stage.PLACE, Stage.RELEASE) and state.holding is None):
            self.missing_steps += 1
            if self.missing_steps > self.config.max_missing_steps:
                return self._fail("missing_observation")
            return Goal(eef.copy(), self.stage in (Stage.GRASP, Stage.LIFT, Stage.TRANSPORT, Stage.PLACE), self.stage, "waiting_for_observation")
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
        if stage == Stage.APPROACH:
            pos, closed = obj + up, False
            if near(pos): self._transition(Stage.DESCEND)
        elif stage == Stage.DESCEND:
            pos, closed = obj, False
            if near(pos): self._transition(Stage.GRASP)
        elif stage == Stage.GRASP:
            pos, closed = obj, True
            if state.holding: self._transition(Stage.LIFT)
        elif stage == Stage.LIFT:
            if not state.holding: return self._fail("object_dropped")
            pos, closed = obj + up, True
            # The object moves with the hand: compare against a fixed lift height.
            if self._lift_height is None:
                self._lift_height = eef[2] + self.config.clearance
            pos = np.array([eef[0], eef[1], self._lift_height])
            if eef[2] >= self._lift_height - self.config.position_tolerance:
                self._lift_height = None
                self._transition(Stage.TRANSPORT)
        elif stage == Stage.TRANSPORT:
            if not state.holding: return self._fail("object_dropped")
            pos, closed = target + up, True
            if near(pos): self._transition(Stage.PLACE)
        elif stage == Stage.PLACE:
            if not state.holding: return self._fail("object_dropped")
            pos, closed = target, True
            if near(pos): self._transition(Stage.RELEASE)
        elif stage == Stage.RELEASE:
            pos, closed = target, False
            if not state.holding: self._transition(Stage.RETREAT)
        else:
            pos, closed = target + up, False
            if near(pos): self._transition(Stage.DONE)
        return Goal(pos.copy(), closed, stage)
