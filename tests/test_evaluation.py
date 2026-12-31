import hashlib
import unittest
import numpy as np

from casahl.evaluation import run_episode, wilson_interval
from casahl.target50 import run_case

RGB_HASH = hashlib.sha256(np.zeros((3, 256, 256, 3), dtype=np.uint8).tobytes()).hexdigest()


class Space:
    def contains(self, action): return True

class Environment:
    action_space = Space()
    def reset(self, seed): self.i = 0; return {"public": 1}, {"success": False}
    def step(self, action):
        self.i += 1
        return {"public": self.i}, 0.0, False, False, {"success": self.i == 2, "secret": 123}

class Policy:
    def reset(self, seed): pass
    def act(self, obs):
        assert "secret" not in obs and "success" not in obs
        return {"x": np.zeros(1)}


class TargetObs:
    def __init__(self, step):
        self.metadata = {"case_id":"target50-1", "task_name":"task", "horizon":2,
            "camera_names":["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"],
            "control_frequency_hz":20, "success_check_interval":1, "step":step,
            "native_action_parts":{"right":[0,6], "right_gripper":[6,7], "base":[7,10], "torso":[10,11]},
            "initial_state_verified":True, "rgb_sha256":RGB_HASH, "success":step==2,
            "terminated":False, "truncated":step==2}
        if step == 0:
            self.arrays = {"history_rgb":np.zeros((1, 3, 256, 256, 3), dtype=np.uint8),
                           "state_history":np.zeros((1,16)), "history_steps":np.array([0])}
        else:
            self.metadata["success_last_checked_step"] = step
            self.arrays = {"rgb":np.full((3, 256, 256, 3), step, dtype=np.uint8),
                           "state16":np.full(16, step, dtype=float),
                           "transition_states":np.full((1,16), step, dtype=float),
                           "transition_steps":np.array([step]),
                           "applied_actions":np.zeros((1,12), dtype=np.float32)}
        self.done = step == 2
        self.environment_id = "world"

class Client:
    def __init__(self): self.closed = False
    def create(self, **kwargs): return TargetObs(0)
    def step(self, obs, action, **kwargs): return TargetObs(obs.metadata["step"] + 1)
    def close(self, env_id): self.closed = True

class TestPolicy:
    def reset(self): self.steps = []
    def act(self, obs):
        assert set(obs) == {"rgb", "state16", "command"}
        self.steps.append((int(obs["rgb"][0, 0, 0, 0]), float(obs["state16"][0])))
        return np.zeros((1,12), dtype=np.float32)

class EvaluationTests(unittest.TestCase):
    def test_episode_observation_boundary_and_success(self):
        log=[]; result=run_episode(Environment(), Policy(), 3, 5, log.append)
        self.assertEqual(result["stop_reason"], "success")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(len(log), 2)

    def test_wilson(self):
        low, high = wilson_interval(0, 10)
        self.assertAlmostEqual(low, 0.)
        self.assertAlmostEqual(high, .2775, places=4)
        with self.assertRaises(ValueError): wilson_interval(0, 0)

    def test_target50_partial_and_cleanup(self):
        case = {"case_id":"target50-1", "command":"put it away", "match":
                {"task_name":"task", "official_horizon":2, "suite":"atomic_seen"}}
        client = Client()
        result=run_case(client, case, TestPolicy(), RGB_HASH, max_steps=1)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(client.closed)
        client = Client()
        with self.assertRaisesRegex(ValueError, "RGB"):
            run_case(client, case, TestPolicy(), "wrong")
        self.assertTrue(client.closed)
        client = Client()
        policy = TestPolicy()
        frames = []
        result=run_case(client, case, policy, RGB_HASH, trace=lambda _, rgb: frames.append(int(rgb[0, 0, 0, 0])))
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["success"])
        self.assertEqual(policy.steps, [(0, 0.), (1, 1.)])
        self.assertEqual(frames, [0, 1])

    def test_target50_rejects_unsynchronized_step_and_incorrect_action(self):
        case = {"case_id":"target50-1", "command":"put it away", "match":
                {"task_name":"task", "official_horizon":2, "suite":"atomic_seen"}}
        for field, message in (("transition_steps", "transition step"),
                               ("transition_states", "transition state"),
                               ("success_last_checked_step", "success was not checked"),
                               ("applied_actions", "exactly one requested control step")):
            with self.subTest(field=field):
                class StaleClient(Client):
                    def step(self, obs, action, **kwargs):
                        observation = TargetObs(1)
                        if field in observation.metadata:
                            observation.metadata[field] = 0
                        else:
                            observation.arrays[field][0] += 1
                        return observation
                client = StaleClient()
                with self.assertRaisesRegex(ValueError, message):
                    run_case(client, case, TestPolicy(), RGB_HASH)
                self.assertTrue(client.closed)

    def test_target50_rejects_corrupted_rgb_despite_matching_metadata(self):
        case = {"case_id":"target50-1", "command":"put it away", "match":
                {"task_name":"task", "official_horizon":2, "suite":"atomic_seen"}}
        class CorruptClient(Client):
            def create(self, **kwargs):
                observation = TargetObs(0)
                observation.arrays["history_rgb"][0, 0, 0, 0, 0] = 1
                return observation
        client = CorruptClient()
        with self.assertRaisesRegex(ValueError, "received initial RGB"):
            run_case(client, case, TestPolicy(), RGB_HASH)
        self.assertTrue(client.closed)

if __name__ == "__main__": unittest.main()
