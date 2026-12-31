"""Probe RoboCasa and run an explicitly labelled random connectivity baseline."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np

from .evaluation import RandomPolicy, run_episode, wilson_interval


def describe(value):
    arr = np.asarray(value)
    result = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    if isinstance(value, str):
        result["value"] = value
    return result


def versions():
    result = {"python": platform.python_version()}
    for name in ("casahl", "robocasa", "robosuite", "mujoco", "gymnasium", "numpy"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "random", "code"))
    parser.add_argument("--task", default="PickPlaceCounterToSink")
    parser.add_argument("--split", default="pretrain", choices=("pretrain", "target"))
    parser.add_argument("--seeds", default="0", help="comma-separated episode seeds")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--no-render", action="store_true", help="probe only: camera images are blank")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        seeds = [int(s) for s in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    if len(seeds) != len(set(seeds)) or not seeds or args.max_steps < 1:
        parser.error("seeds must be distinct and max-steps must be positive")
    if args.mode == "code" and args.no_render:
        parser.error("the code policy requires camera rendering")
    if args.mode == "code" and args.task != "PickPlaceCounterToCabinet":
        parser.error("the code policy currently supports PickPlaceCounterToCabinet only")
    try:
        import gymnasium as gym
        import robocasa  # noqa: F401, registers environments
    except ImportError as e:
        parser.exit(2, f"RoboCasa dependencies unavailable: {e}\n")
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"mode": args.mode, "task": args.task, "split": args.split, "seeds": seeds,
              "max_steps": args.max_steps, "render_enabled": not args.no_render, "versions": versions(), "status": "started"}
    result_path = args.output / "summary.json"
    env = None
    try:
        env = gym.make(f"robocasa/{args.task}", split=args.split, seed=seeds[0], enable_render=not args.no_render)
        obs, info = env.reset(seed=seeds[0])
        result.update(observations={k: describe(v) for k, v in obs.items()},
                      action_space=str(env.action_space), reset_info_keys=sorted(info))
        if args.mode in ("random", "code"):
            if args.mode == "random":
                policy = RandomPolicy(env.action_space)
            else:
                from .gym_policy import RoboCasaGymPolicy
                policy = RoboCasaGymPolicy()
            with (args.output / "trace.jsonl").open("w") as trace_file:
                def record(row):
                    trace_file.write(json.dumps(row, allow_nan=False) + "\n")
                episodes = []
                for seed in seeds:
                    def write_step(row, current_seed=seed):
                        record({"seed": current_seed, **row})
                    episodes.append(run_episode(env, policy, seed, args.max_steps, write_step))
            n_success = sum(x["success"] for x in episodes)
            result.update(episodes=episodes, successes=n_success, success_rate=n_success / len(episodes),
                          success_rate_wilson_95=wilson_interval(n_success, len(episodes)))
        result["status"] = "completed"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if env is not None:
            env.close()
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Wrote {result_path}")


if __name__ == "__main__":
    main()
