"""Experimental public-RGB policy for open-cabinet pick and place."""
import cv2
import numpy as np

from .controller import NativeController
from .depth import cabinet_grasp, cloud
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
        self.open_gap = None
        self.grasp_yaw = None
        self.controller.desired_rotation = np.diag([1., -1., -1.])
        self._diagnostics={}

    def diagnostics(self):
        """Latest policy-side measurements, derived only from public input."""
        return dict(self._diagnostics)

    @staticmethod
    def _detection(detection):
        pixel = [float(x) for x in detection.pixel]
        return {"position_base": detection.position.tolist(),
                "pixel": pixel if np.isfinite(pixel).all() else None,
                "support_points": int(detection.count), "score": float(detection.score)}

    def act(self, observation):
        state=np.asarray(observation['state16'],dtype=float)
        base,hand=state16_poses(state)
        self.steps += 1
        self._diagnostics={"step": self.steps, "stage_before": self.skill.stage.value,
                           "eef_position_base": hand.position.tolist(),
                           "gripper_gap": abs(float(state[14]-state[15]))}
        if self.skill.stage in (Stage.DONE,Stage.FAILED):
            return self.controller.action(state,None,False)
        def estimate():
            if isinstance(self.perception, StereoPerception):
                return self.perception.estimate(observation['rgb'], observation['command'], state16=state)
            return self.perception.estimate(observation['rgb'], observation['command'])
        if self.object_position is None or self.target_position is None:
            try:
                if 'depth' in observation and isinstance(self.perception, StereoPerception):
                    from .perception import command_color
                    command_color(observation['command'])
                    try:
                        obj, target, self.grasp_yaw = cabinet_grasp(cloud(observation['depth']))
                    except PerceptionError as exc:
                        self._diagnostics['depth_error'] = str(exc)
                        obj, target = estimate()
                    else:
                        c, s = np.cos(self.grasp_yaw), np.sin(self.grasp_yaw)
                        self.controller.desired_rotation = np.array([[c, s, 0.], [s, -c, 0.], [0., 0., -1.]])
                        self._diagnostics['grasp_yaw'] = self.grasp_yaw
                else:
                    obj,target=estimate()
                self.object_world=base.transform(obj.position)
                self.target_world=base.transform(target.position)
                self.object_position=obj.position.copy()
                self.target_position=target.position.copy()
                self.error=None
                self.missing_steps=0
                self._diagnostics.update(perception="accepted", object_detection=self._detection(obj),
                                         target_detection=self._detection(target))
            except PerceptionError as exc:
                self.error=str(exc)
                self._diagnostics.update(perception="failed", perception_error=self.error)
                self.missing_steps += 1
                if self.missing_steps > 10:
                    self.skill._fail("perception_unavailable")
                return self.controller.action(state,None,False)
        self.object_position=base.inverse_transform(self.object_world)
        self.target_position=base.inverse_transform(self.target_world)
        stage=self.skill.stage
        # Near contact the fingers occlude the object. Maintain the last
        # reliable world estimate rather than following the occluder.
        if stage == Stage.APPROACH and self.grasp_yaw is None and self.steps % 8 == 0:
            try:
                obj, target = estimate()
                if np.linalg.norm(obj.position-self.object_position) < .04:
                    self.object_position = obj.position.copy()
                    self.object_world = base.transform(self.object_position)
                    self._diagnostics.update(perception="updated", object_detection=self._detection(obj))
                else:
                    self._diagnostics.update(perception="rejected_drift", object_detection=self._detection(obj))
                if np.linalg.norm(target.position-self.target_position) < .06:
                    self.target_position = target.position.copy()
                    self.target_world = base.transform(self.target_position)
                    self._diagnostics.update(target_detection=self._detection(target))
            except PerceptionError as exc:
                self._diagnostics.update(perception="update_failed", perception_error=str(exc))
        gap=abs(float(state[14]-state[15]))
        self.gaps=(self.gaps+[gap])[-5:]
        gap_stable=len(self.gaps)==5 and max(self.gaps)-min(self.gaps)<.0015
        holding=None
        if stage == Stage.GRASP:
            if self.grip_steps == 0:
                self.open_gap = gap
                self.gaps = [gap]
                gap_stable = False
            self.grip_steps += 1
            holding=(self.grip_steps >= self.settle_steps and gap_stable and
                     .004 < gap < self.open_gap - .001)
            if holding and self.grasp_offset is None:
                self.grasp_offset=self.object_position-hand.position
        elif stage in (Stage.LIFT,Stage.RETRACT,Stage.RAISE,Stage.INSERT,Stage.TRANSPORT,Stage.PLACE):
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
        result=self.skill.act(SceneState(hand.position,self.object_position,target_position,holding,orientation_ready,
                                         base_height=float(base.position[2])))
        if stage == Stage.GRASP and self.skill.stage == Stage.APPROACH:
            self.grip_steps = 0
            self.gaps.clear()
            self.grasp_offset = None
            self.open_gap = None
        self._diagnostics.update(object_position_base=self.object_position.tolist(),
                                 target_position_base=self.target_position.tolist(),
                                 grasp_offset_base=None if self.grasp_offset is None else self.grasp_offset.tolist(),
                                 holding=holding, gap_stable=gap_stable,
                                 orientation_error_rad=float(np.linalg.norm(rotation_error)),
                                 goal_position_base=None if result.position is None else result.position.tolist(),
                                 stage_after=self.skill.stage.value, reason=result.reason)
        if result.reason:
            self.error=result.reason
        action = self.controller.action(state,result.position,result.gripper_closed)
        action[0,10] = result.torso
        return action
