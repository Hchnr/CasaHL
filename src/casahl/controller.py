"""Translate metric base-frame goals into PandaOmron native Control12 commands."""
import cv2
import numpy as np

from .geometry import state16_poses


class NativeController:
    """OSC_POSE delta input, as configured by the reference PandaOmron robot.

    The output limits are controller configuration, not measured displacements.
    Real simulator calibration is still required before claiming manipulation
    performance. Base and torso commands are intentionally zero.
    """
    def __init__(self, position_scale=.05, rotation_scale=.5, max_command=.5):
        if not all(np.isfinite(v) and v > 0 for v in (position_scale,rotation_scale,max_command)) or max_command>1:
            raise ValueError("invalid controller limits")
        self.position_scale=position_scale
        self.rotation_scale=rotation_scale
        self.max_command=max_command
        self.desired_rotation=np.diag([1.,-1.,-1.])

    def action(self, state16, position, closed):
        _, hand=state16_poses(state16)
        result=np.zeros((1,12),dtype=np.float32)
        result[0,6]=1. if closed else -1.
        result[0,11]=-1.  # achieved-goal mode
        if position is None:
            return result
        target=np.asarray(position,dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("goal position must be finite and three-dimensional")
        error=target-hand.position
        # Explicit component limits keep each input within the controller contract.
        result[0,:3]=np.clip(error/self.position_scale,-self.max_command,self.max_command)
        delta=self.desired_rotation @ hand.rotation.T
        rotvec,_=cv2.Rodrigues(delta)
        result[0,3:6]=np.clip(rotvec[:,0]/self.rotation_scale,-self.max_command,self.max_command)
        return result
