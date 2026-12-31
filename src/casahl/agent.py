"""Experimental public-RGB policy for open-cabinet pick and place."""
import cv2
import numpy as np

from .controller import NativeController
from .geometry import state16_poses
from .perception import PerceptionError, StereoPerception
from .policy import PickPlacePolicy, SceneState, Stage


class CodePolicy:
    """Stereo geometry, simple language cues and a closed-loop skill.

    Supported tasks and color vocabulary are intentionally narrow; failure to
    establish a sufficiently supported target leads to a neutral action rather
    than reading privileged simulator state. No LLM or neural model is used.
    """
    def __init__(self, perception=None, controller=None, settle_steps=12):
        if settle_steps < 1:
            raise ValueError("settle_steps must be positive")
        self.perception=perception or StereoPerception()
        self.controller=controller or NativeController()
        self.skill=PickPlacePolicy()
        self.settle_steps=settle_steps
        self.reset()

    def reset(self):
        self.skill.reset()
        self.object_position=None
        self.target_position=None
        self.object_world=None
        self.target_world=None
        self.grasp_offset=None
        self.grip_steps=0
        self.release_steps=0
        self.error=None
        self.steps=0
        self.missing_steps=0
        self.gaps=[]

    def act(self, observation):
        state=np.asarray(observation['state16'],dtype=float)
        base,hand=state16_poses(state)
        self.steps += 1
        if self.skill.stage in (Stage.DONE,Stage.FAILED):
            return self.controller.action(state,None,False)
        if self.object_position is None or self.target_position is None:
            try:
                obj,target=self.perception.estimate(observation['rgb'],observation['command'])
                self.object_world=base.transform(obj.position)
                self.target_world=base.transform(target.position)
                self.object_position=obj.position.copy()
                self.target_position=target.position.copy()
            except PerceptionError as exc:
                self.error=str(exc)
                self.missing_steps += 1
                if self.missing_steps > 10:
                    self.skill._fail("perception_unavailable")
                return self.controller.action(state,None,False)
        self.object_position=base.inverse_transform(self.object_world)
        self.target_position=base.inverse_transform(self.target_world)
        stage=self.skill.stage
        if stage in (Stage.APPROACH, Stage.DESCEND) and self.steps % 8 == 0:
            try:
                obj, target = self.perception.estimate(observation['rgb'], observation['command'])
                if np.linalg.norm(obj.position-self.object_position) < .12:
                    self.object_position = obj.position.copy()
                    self.target_position = target.position.copy()
                    self.object_world = base.transform(self.object_position)
                    self.target_world = base.transform(self.target_position)
            except PerceptionError:
                pass
        gap=abs(float(state[14]-state[15]))
        self.gaps=(self.gaps+[gap])[-5:]
        gap_stable=len(self.gaps)==5 and max(self.gaps)-min(self.gaps)<.0015
        holding=None
        if stage == Stage.GRASP:
            self.grip_steps += 1
            holding=self.grip_steps >= self.settle_steps and gap_stable and gap > .004
            if holding and self.grasp_offset is None:
                self.grasp_offset=self.object_position-hand.position
        elif stage in (Stage.LIFT,Stage.TRANSPORT,Stage.PLACE):
            holding=gap > .004
            if self.grasp_offset is not None:
                self.object_position=hand.position+self.grasp_offset
                self.object_world=base.transform(self.object_position)
        elif stage == Stage.RELEASE:
            self.release_steps += 1
            holding=not (self.release_steps >= self.settle_steps and gap > .025)
        target_position=self.target_position
        if stage in (Stage.TRANSPORT, Stage.PLACE, Stage.RELEASE, Stage.RETREAT) and self.grasp_offset is not None:
            target_position=target_position-self.grasp_offset
        rotation_error,_=cv2.Rodrigues(self.controller.desired_rotation @ hand.rotation.T)
        orientation_ready=np.linalg.norm(rotation_error)<.20
        result=self.skill.act(SceneState(hand.position,self.object_position,target_position,holding,orientation_ready))
        if result.reason:
            self.error=result.reason
        return self.controller.action(state,result.position,result.gripper_closed)
