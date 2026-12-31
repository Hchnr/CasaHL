# CasaHL

CasaHL explores code-based, non-neural policies for RoboCasa. This initial increment provides an observation-driven pick-and-place skill, evaluation scaffolding and protocol checks. **It is not yet an end-to-end RoboCasa policy:** visual object/target localization, grasp verification, controller calibration and the bridge from Cartesian goals to native actions still need implementation and real simulator validation. No task success or generalization claim is made yet.

## Install and test the standalone components

Python 3.11 or later and NumPy are required. The tests use Python's standard `unittest` runner.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
```

`PickPlacePolicy` consumes estimated end-effector, object and target positions in one metric frame, plus a grasp-status estimate. It emits Cartesian goals and retains its own stage/history. It accepts no simulator handle or success signal. These positions and grasp status must come from an actual perception implementation; they are not outputs of RoboCasa's standard Gym wrapper. The initial skill assumes that its position goals are appropriate for the end effector; grasp offsets, orientation, obstacles and reachability are not yet solved.

## Local RoboCasa probe

Install RoboCasa and its assets following the [official setup instructions](https://github.com/robocasa/robocasa#installation). For reproducibility, the first integration attempt used RoboCasa commit `8471065f52d088a0070d310c0d6ed599d099089e`, robosuite commit `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`, MuJoCo 3.3.1, NumPy 2.2.5 and Python 3.12.3. The official instructions recommend Python 3.11; validate and record your actual environment and asset versions before comparing results.

```sh
# Use the same Python environment that contains RoboCasa and CasaHL.
MUJOCO_GL=egl python -m casahl.cli probe --task PickPlaceCounterToSink \
  --split pretrain --seeds 0 --output outputs/probe
MUJOCO_GL=egl python -m casahl.cli random --task PickPlaceCounterToSink \
  --split pretrain --seeds 0,1 --max-steps 100 --output outputs/random
```

The probe records observation shapes and action space; `--no-render` yields blank camera images. The random policy is a connectivity baseline, **not** the planned manipulation policy. Each invocation requires a new output directory and writes status and configuration to `summary.json`; random rollouts additionally write step traces. The local runner stops on the first reported success, termination, truncation or step limit, and reports a Wilson interval. This is a local diagnostic, not the Target50 scoring protocol.

## Frozen Target50 qualification

`casahl.target50` separately implements a single-control-step SDK loop based on the evaluation protocol in `innata-framework-inference`. It validates case identity, official horizon, synchronized RGB/State16, 20 Hz, per-step success checking, initial simulator state and the supplied frozen RGB hashes. It passes only RGB, State16 and the case command to a policy. The zero-action CLI is limited to 1–32 steps and labels unfinished cases `partial`:

```sh
python -m casahl.target50_cli \
  --sdk-zip /path/to/robocasa_env_client.zip \
  --cases /path/to/robocasa-target50.json \
  --case target50-001-00 \
  --initial-metadata /path/to/target50-001-00/initial_metadata.json \
  --env-url "$CASA_ENV_URL" --token-file "$CASA_ENV_TOKEN_FILE" \
  --max-steps 4 --output outputs/target50-probe
```

The SDK and frozen artifacts are not included. No privileged simulator state is requested. This probe has not yet been run against the reference simulator in this environment; it must pass its snapshot checks before any comparison. The initial `PickPlaceCounterToSink` task is absent from the reference Target50 manifest, so a comparable evaluation requires selecting a shared task and matching all other conditions. Never treat partial probes, random actions or privileged-state debugging as policy benchmark results.
