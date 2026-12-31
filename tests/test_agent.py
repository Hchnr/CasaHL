import unittest
import json
import numpy as np

from casahl.agent import CodePolicy
from casahl.controller import NativeController
from casahl.perception import Detection, PerceptionError, command_color, find_object
from casahl.policy import Stage


class FakePerception:
    def estimate(self, rgb, command):
        return Detection(np.array([.4,.1,.1]),(5.,5.),20,1.), Detection(np.array([.55,-.1,.4]),(6.,6.),20,1.)

class MissingPerception:
    def estimate(self, rgb, command): raise PerceptionError("not found")

class AgentTests(unittest.TestCase):
    def state(self):
        return np.array([0,0,0,0,0,0,1, .2,0,.35, 1,0,0,0, .025,-.025],dtype=float)

    def test_native_control_contract(self):
        c=NativeController(max_command=.5)
        state=self.state()
        action=c.action(state,np.array([.3,-.1,.35]),True)
        self.assertEqual(action.shape,(1,12))
        np.testing.assert_allclose(action[0,:3],[.5,-.5,0],atol=1e-6)
        np.testing.assert_allclose(action[0,3:6],0,atol=1e-6)
        self.assertEqual(action[0,6],1)
        self.assertEqual(action[0,11],-1)
        self.assertTrue(np.all(np.abs(action)<=1))

    def test_closed_loop_reaches_done_in_kinematic_fixture(self):
        agent=CodePolicy(perception=FakePerception(),settle_steps=5)
        state=self.state()
        obs={'state16':state,'rgb':None,'command':'pick brown object into cabinet'}
        for _ in range(250):
            action=agent.act(obs)
            state[7:10] += action[0,:3] * .05
            state[14:16] = [.01,-.01] if action[0,6] > 0 else [.025,-.025]
            if agent.skill.stage in (Stage.DONE,Stage.FAILED): break
        self.assertEqual(agent.skill.stage,Stage.DONE,agent.error)
        self.assertLess(np.linalg.norm(agent.object_position-np.array([.55,-.1,.4])),.15)

    def test_open_jaws_after_empty_grasp_do_not_count_as_holding(self):
        agent = CodePolicy(perception=FakePerception(), settle_steps=5)
        state = self.state()
        obs = {'state16': state, 'rgb': None, 'command': 'place in cabinet'}
        for _ in range(210):
            action = agent.act(obs)[0]
            state[7:10] += action[:3] * .05
            # Close on air on the first attempt. On retry the hand remains
            # completely open, as happens during actuator delay.
            closed = action[6] > 0 and not agent.skill.retries
            state[14:16] = [.0005, -.0005] if closed else [.039, -.039]
            self.assertNotEqual(agent.skill.stage, Stage.LIFT)
        self.assertEqual(agent.skill.retries, 1)

    def test_upper_shelf_clears_lip_before_raising_torso(self):
        class UpperShelf:
            def estimate(self, rgb, command):
                return (Detection(np.array([.48, .05, .23]), (5., 5.), 20, 1.),
                        Detection(np.array([.64, -.09, .81]), (6., 6.), 20, 1.))

        agent = CodePolicy(perception=UpperShelf())
        state = self.state()
        state[2], state[9] = .70, .60
        stages = []
        for _ in range(300):
            action = agent.act({'state16': state, 'rgb': None, 'command': 'into cabinet'})[0]
            stages.append(agent.skill.stage)
            if state[9] > .39 and Stage.GRASP not in stages:
                self.assertLessEqual(state[7], .25)
            if action[10] > 0:
                self.assertIn(Stage.RETRACT, stages)
                self.assertLess(state[7], .34)
                self.assertGreater(action[6], 0)
            state[2] += .05 * action[10]
            state[7:10] += .05 * action[:3]
            state[14:16] = [.012, -.012] if action[6] > 0 else [.038, -.038]
            if agent.skill.stage == Stage.DONE:
                break
        self.assertIn(Stage.INSERT, stages)
        self.assertEqual(agent.skill.stage, Stage.DONE)
        self.assertAlmostEqual(state[2], 1.03, delta=.025)

    def test_public_diagnostics_and_recovery(self):
        class RecoveringPerception:
            def __init__(self): self.calls=0
            def estimate(self, rgb, command):
                self.calls += 1
                if self.calls == 1: raise PerceptionError("temporary")
                return (Detection(np.array([.4,.1,.1]),(5.,5.),20,1.),
                        Detection(np.array([.55,-.1,.4]),(float("nan"),float("nan")),20,1.))
        agent=CodePolicy(perception=RecoveringPerception())
        obs={'state16':self.state(),'rgb':None,'command':'brown cabinet'}
        agent.act(obs)
        self.assertEqual(agent.diagnostics()['perception'], 'failed')
        agent.act(obs)
        diag=agent.diagnostics()
        self.assertEqual(diag['perception'], 'accepted')
        self.assertIsNone(diag['target_detection']['pixel'])
        self.assertIsNone(agent.error)
        self.assertEqual(agent.missing_steps,0)
        json.dumps(diag,allow_nan=False)
        agent.reset()
        self.assertEqual(agent.diagnostics(),{})

    def test_missing_perception_fails_closed(self):
        agent=CodePolicy(perception=MissingPerception())
        obs={'state16':self.state(),'rgb':None,'command':'brown cabinet'}
        for _ in range(11): action=agent.act(obs)
        self.assertEqual(agent.skill.stage,Stage.FAILED)
        self.assertTrue(np.all(action[0,:6]==0))
        self.assertEqual(action[0,6],-1)

    def test_color_selection_and_ambiguity(self):
        self.assertEqual(command_color('Place the brown item in the cabinet'),'brown')
        self.assertIsNone(command_color('put the item in the cabinet'))
        with self.assertRaises(PerceptionError): command_color('put the item in the oven')
        rgb=np.zeros((256,256,3),dtype=np.uint8);rgb[10:16,10:16]=[170,95,40]
        valid=np.zeros((256,256),dtype=bool);valid[10:16,10:16]=True
        points=np.zeros((256,256,3));points[10:16,10:16]=[.5,.1,.2]
        candidate=find_object(points,rgb,valid,'brown')
        np.testing.assert_allclose(candidate.position,[.5,.1,.2])
        rgb[20:26,20:26]=[170,95,40];valid[20:26,20:26]=True;points[20:26,20:26]=[.6,-.1,.2]
        with self.assertRaisesRegex(PerceptionError,'ambiguous'): find_object(points,rgb,valid,'brown')

class GymAdapterTests(unittest.TestCase):
    def test_public_observation_and_native_action_mapping(self):
        from casahl.gym_policy import RoboCasaGymPolicy
        class FakePolicy:
            def reset(self): pass
            def act(self, obs):
                assert set(obs) == {'rgb','state16','command'}
                assert obs['rgb'].shape == (3,256,256,3)
                return np.array([[.1,.2,.3,.4,.5,.6,1,0,0,0,0,-1]],dtype=np.float32)
        image=np.zeros((256,256,3),np.uint8)
        obs={'state.base_position':[0,0,0],'state.base_rotation':[0,0,0,1],
             'state.end_effector_position_relative':[.2,0,.3],
             'state.end_effector_rotation_relative':[0,0,0,1],'state.gripper_qpos':[.02,-.02],
             'video.robot0_agentview_left':image,'video.robot0_eye_in_hand':image,
             'video.robot0_agentview_right':image,'annotation.human.task_description':'test'}
        p=RoboCasaGymPolicy(FakePolicy());p.reset(1);action=p.act(obs)
        np.testing.assert_allclose(action['action.end_effector_position'],[.1,.2,.3])
        np.testing.assert_allclose(action['action.end_effector_rotation'],[.4,.5,.6])
        self.assertEqual(action['action.gripper_close'][0],1)
        self.assertEqual(action['action.control_mode'][0],-1)

if __name__=='__main__': unittest.main()
