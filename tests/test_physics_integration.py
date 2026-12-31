"""Optional real PandaOmron controller test without RoboCasa kitchen assets."""
import os
import unittest
import numpy as np


@unittest.skipUnless(os.environ.get('CASAHL_TEST_ROBOSUITE')=='1', 'set CASAHL_TEST_ROBOSUITE=1 with robosuite installed')
class PandaPhysicsTests(unittest.TestCase):
    def test_cartesian_direction_and_gripper_with_actual_part_map(self):
        os.environ.setdefault('MUJOCO_GL','egl')
        import robosuite as suite
        from robosuite.controllers import load_composite_controller_config
        from casahl.controller import NativeController
        env=suite.make('Lift',robots='PandaOmron',controller_configs=load_composite_controller_config(robot='PandaOmron'),
                       has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,ignore_done=True,control_freq=20,seed=0)
        def state(o):
            return np.concatenate([o[k] for k in ('robot0_base_pos','robot0_base_quat','robot0_base_to_eef_pos',
                                   'robot0_base_to_eef_quat','robot0_gripper_qpos')])
        def map_to_sim(native):
            parts=env.robots[0].composite_controller._action_split_indexes
            output=np.zeros(12)
            output[slice(*parts['right'])]=native[:6]
            output[slice(*parts['right_gripper'])]=native[6]
            output[slice(*parts['base'])]=native[7:10]
            output[slice(*parts['torso'])]=native[10]
            output[-1]=native[11]
            return output
        try:
            obs=env.reset(); s=state(obs);start=s[7:10].copy();base_height=s[2]
            goal=start+np.array([.05,0,0]);controller=NativeController()
            for _ in range(20):
                obs,_,_,_=env.step(map_to_sim(controller.action(s,goal,False)[0]));s=state(obs)
            self.assertGreater(s[7]-start[0],.02)
            self.assertLess(np.linalg.norm(s[7:10]-goal),.04)
            self.assertLess(abs(s[2]-base_height),.01)
            opened=abs(s[14]-s[15])
            for _ in range(20):
                obs,_,_,_=env.step(map_to_sim(controller.action(s,None,True)[0]));s=state(obs)
            closed=abs(s[14]-s[15])
            self.assertGreater(opened-closed,.025)
        finally:
            env.close()

if __name__=='__main__': unittest.main()
