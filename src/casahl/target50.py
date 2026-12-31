"""Reference-compatible frozen-case protocol, independent of a policy backend."""
import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np

CAMERAS = ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"]


def load_cases(path):
    cases = json.loads(Path(path).read_text())["cases"]
    result = {}
    for row in cases:
        case_id = row["case_id"]
        if not case_id.startswith("target50-") or Path(case_id).name != case_id or case_id in result:
            raise ValueError(f"invalid or duplicate case id: {case_id!r}")
        result[case_id] = row
    return result


def validate_observation(observation, case, initial_rgb_sha256=None):
    meta, arrays = observation.metadata, observation.arrays
    match = case["match"]
    for name, expected in (("case_id", case["case_id"]), ("task_name", match["task_name"]),
                           ("horizon", match["official_horizon"]), ("camera_names", CAMERAS),
                           ("control_frequency_hz", 20), ("success_check_interval", 1)):
        if meta.get(name) != expected:
            raise ValueError(f"unexpected {name}: {meta.get(name)!r}; expected {expected!r}")
    expected_parts={"right":[0,6], "right_gripper":[6,7], "base":[7,10], "torso":[10,11]}
    if meta.get("native_action_parts") != expected_parts:
        raise ValueError("native Control12 action slots do not match the reference controller")
    if not 0 <= meta["step"] <= meta["horizon"]:
        raise ValueError("invalid step")
    if initial_rgb_sha256 is not None and meta["step"] != 0:
        raise ValueError("frozen episode did not start at step zero")
    if meta["step"] == 0:
        # Create includes history by default. Check its last sample against the
        # frozen snapshot before giving the first observation to the policy.
        if arrays["history_steps"][-1] != 0:
            raise ValueError("observation history is not synchronized")
        rgb = arrays["history_rgb"][-1]
        state = arrays["state_history"][-1]
    else:
        # Even without RGB history, the SDK reports one transition index and
        # state for each applied action, and the current camera/state bundle.
        rgb, state = arrays["rgb"], arrays["state16"]
        if not np.array_equal(arrays.get("transition_steps"), [meta["step"]]):
            raise ValueError("transition step is not synchronized")
        if not np.array_equal(arrays.get("transition_states"), state[None, :]):
            raise ValueError("transition state is not synchronized")
        if meta.get("success_last_checked_step") != meta["step"]:
            raise ValueError("success was not checked at the current step")
    if rgb.shape != (3, 256, 256, 3) or rgb.dtype != np.uint8 or state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("invalid RGB or State16")
    if meta["step"] == 0:
        if meta.get("initial_state_verified") is not True:
            raise ValueError("frozen initial state was not verified")
        if initial_rgb_sha256 is None or meta.get("rgb_sha256") != initial_rgb_sha256:
            raise ValueError("frozen initial RGB snapshots do not match")
        actual_rgb_sha256 = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        if actual_rgb_sha256 != initial_rgb_sha256:
            raise ValueError("received initial RGB data does not match the frozen RGB hash")
        if (meta.get("initial_rgb_validation") or "strict") != "strict":
            raise ValueError("initial RGB validation is not strict")
    return rgb, state


def run_case(client, case, policy, initial_rgb_sha256, max_steps=0, trace=None):
    """Run a frozen case; a short run is partial and not a benchmark result."""
    if max_steps < 0:
        raise ValueError("max_steps must be nonnegative")
    obs = None
    started = time.monotonic()
    request_id = uuid.uuid4().hex
    try:
        obs = client.create(case_id=case["case_id"], request_id=request_id + "-create")
        rgb, state = validate_observation(obs, case, initial_rgb_sha256)
        simulator_identity={k: obs.metadata.get(k) for k in
                            ("renderer_backend", "initial_state_verified", "initial_rgb_validation", "rgb_sha256")}
        policy.reset()
        while not obs.done:
            step = obs.metadata["step"]
            if max_steps and step >= max_steps:
                break
            # Only raw public arrays and task instruction are passed to the policy;
            # metadata includes success and other evaluation-only information.
            policy_started = time.monotonic()
            action = np.asarray(policy.act({"rgb": rgb, "state16": state,
                                            "command": case["command"]}))
            policy_seconds = time.monotonic() - policy_started
            if action.shape != (1, 12) or action.dtype not in (np.float32, np.float64) or not np.isfinite(action).all():
                raise ValueError("policy must return one finite float Control12 command")
            if trace is not None:
                trace({"step":step, "action":action[0].tolist(),
                       "stage":getattr(getattr(policy, "skill", None), "stage", None),
                       "policy_error":getattr(policy, "error", None), "policy_seconds":policy_seconds,
                       "diagnostics":policy.diagnostics() if callable(getattr(policy, "diagnostics", None)) else None,
                       "simulator_identity":simulator_identity}, rgb)
            obs = client.step(obs, action, request_id=f"{request_id}-step-{step}",
                              include_history=False, return_transitions=False)
            rgb, state = validate_observation(obs, case)
            if obs.metadata["step"] != step + 1 or not np.array_equal(obs.arrays["applied_actions"], action):
                raise ValueError("simulator did not apply exactly one requested control step")
        meta = obs.metadata
        return {"case_id": case["case_id"], "suite": case["match"]["suite"],
                "status": "completed" if obs.done else "partial", "success": bool(meta["success"]),
                "terminated": bool(meta["terminated"]), "truncated": bool(meta["truncated"]),
                "steps": meta["step"], "elapsed_seconds": time.monotonic() - started,
                "policy_stage":getattr(getattr(policy, "skill", None), "stage", None),
                "policy_error":getattr(policy, "error", None), "simulator_identity":simulator_identity}
    finally:
        if obs is not None:
            client.close(obs.environment_id)


class ZeroPolicy:
    """Bounded connectivity probe; never report it as the planned policy."""
    def reset(self):
        pass

    def act(self, observation):
        return np.zeros((1, 12), dtype=np.float32)
