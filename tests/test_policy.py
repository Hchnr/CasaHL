import unittest
import numpy as np

from casahl.policy import PickPlacePolicy, PolicyConfig, SceneState, Stage


class PolicyTests(unittest.TestCase):
    def test_closed_loop_retargets_and_reaches_done(self):
        policy = PickPlacePolicy(PolicyConfig(clearance=0.1, position_tolerance=0.01))
        obj = np.array([0.3, 0.2, 0.4]); target = np.array([0.7, 0.1, 0.3])
        def act(eef, holding=False):
            return policy.act(SceneState(np.array(eef), obj, target, holding))
        first = act([0, 0, 0])
        np.testing.assert_allclose(first.position, obj + [0, 0, 0.1])
        obj += [0.1, 0, 0]
        np.testing.assert_allclose(act([0, 0, 0]).position, obj + [0, 0, 0.1])
        act(obj + [0, 0, 0.1]); self.assertEqual(policy.stage, Stage.DESCEND)
        act(obj); self.assertEqual(policy.stage, Stage.GRASP)
        self.assertTrue(act(obj).gripper_closed)
        act(obj, True); self.assertEqual(policy.stage, Stage.LIFT)
        lift = act(obj, True)
        act(lift.position, True); self.assertEqual(policy.stage, Stage.TRANSPORT)
        act(target + [0, 0, 0.1], True); self.assertEqual(policy.stage, Stage.PLACE)
        act(target, True); self.assertEqual(policy.stage, Stage.RELEASE)
        self.assertFalse(act(target, True).gripper_closed)
        act(target, False); self.assertEqual(policy.stage, Stage.RETREAT)
        act(target + [0, 0, 0.1]); self.assertEqual(policy.stage, Stage.DONE)

    def test_missing_observation_stops_and_reset_clears_state(self):
        p = PickPlacePolicy(PolicyConfig(max_missing_steps=1))
        state = SceneState(np.zeros(3), None, None, None)
        self.assertEqual(p.act(state).reason, "waiting_for_observation")
        self.assertEqual(p.act(state).reason, "missing_observation")
        p.reset()
        self.assertEqual(p.stage, Stage.APPROACH)
        self.assertEqual(p.missing_steps, 0)

    def test_drop_and_timeout(self):
        p = PickPlacePolicy(PolicyConfig(max_stage_steps=1))
        state = SceneState(np.zeros(3), np.ones(3), np.ones(3), False)
        p.act(state)
        self.assertEqual(p.act(state).reason, "stage_timeout")
        p.reset(); p._transition(Stage.TRANSPORT)
        self.assertEqual(p.act(state).reason, "object_dropped")

    def test_nonfinite_position_rejected(self):
        p = PickPlacePolicy()
        with self.assertRaises(ValueError):
            p.act(SceneState(np.array([np.nan, 0, 0]), np.ones(3), np.ones(3), False))

if __name__ == "__main__": unittest.main()
