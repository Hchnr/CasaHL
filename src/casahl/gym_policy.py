"""Map public RoboCasa Gym observations and actions to the code policy."""
import numpy as np

from .agent import CodePolicy


class RoboCasaGymPolicy:
    def __init__(self, policy=None):
        self.policy=policy or CodePolicy()

    def reset(self, seed=None):
        self.policy.reset()

    def diagnostics(self):
        return self.policy.diagnostics()

    def act(self, observation):
        state=np.concatenate([np.asarray(observation[key],dtype=float) for key in (
            'state.base_position','state.base_rotation','state.end_effector_position_relative',
            'state.end_effector_rotation_relative','state.gripper_qpos')])
        rgb=np.stack([observation[key] for key in ('video.robot0_agentview_left',
                      'video.robot0_eye_in_hand','video.robot0_agentview_right')])
        command=observation['annotation.human.task_description']
        action=np.asarray(self.policy.act({'state16':state,'rgb':rgb,'command':command}))
        if action.shape != (1,12) or not np.isfinite(action).all():
            raise ValueError('policy must return one finite Control12 action')
        a=action[0].astype(np.float32)
        # Gym converter thresholds gripper and mode at .5; the native protocol
        # uses +/-1. Both preserve the same open/closed and achieved/desired modes.
        return {'action.end_effector_position':a[:3], 'action.end_effector_rotation':a[3:6],
                'action.gripper_close':a[6:7], 'action.base_motion':a[7:11],
                'action.control_mode':a[11:12]}
