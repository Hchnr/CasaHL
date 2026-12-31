"""Evaluation utilities that keep success separate from policy observations."""
import math
import time


def wilson_interval(successes: int, count: int, z: float = 1.959963984540054):
    if count <= 0 or not 0 <= successes <= count:
        raise ValueError("expected 0 <= successes <= count and count > 0")
    p = successes / count
    den = 1 + z * z / count
    mid = (p + z * z / (2 * count)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * count)) / count) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def run_episode(env, policy, seed, max_steps, trace=None):
    """Gymnasium episode; policy receives only obs, never env, reward or info."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    observation, _ = env.reset(seed=seed)
    policy.reset(seed)
    start = time.monotonic()
    for step in range(max_steps):
        policy_started = time.monotonic()
        action = policy.act(observation)
        policy_seconds = time.monotonic() - policy_started
        if not env.action_space.contains(action):
            raise ValueError(f"policy returned action outside action_space at step {step}")
        observation, reward, terminated, truncated, info = env.step(action)
        if "success" not in info:
            raise ValueError("environment did not provide info['success']")
        success = bool(info["success"])
        if trace is not None:
            trace({"step": step + 1, "action": {k: v.tolist() for k, v in action.items()}, "reward": float(reward), "success": success, "terminated": bool(terminated), "truncated": bool(truncated),
                   "policy_seconds": policy_seconds,
                   "diagnostics": policy.diagnostics() if callable(getattr(policy, "diagnostics", None)) else None})
        if success or terminated or truncated:
            break
    return {"seed": seed, "steps": step + 1, "success": success,
            "terminated": bool(terminated), "truncated": bool(truncated),
            "stop_reason": "success" if success else "terminated" if terminated else "truncated" if truncated else "step_limit",
            "elapsed_seconds": time.monotonic() - start}


class RandomPolicy:
    """Connectivity baseline, not a meaningful manipulation policy."""
    def __init__(self, action_space):
        self.action_space = action_space

    def reset(self, seed):
        self.action_space.seed(seed)

    def act(self, observation):
        return self.action_space.sample()
