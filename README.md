# CasaHL

CasaHL is an experimental non-neural RoboCasa policy and evaluation harness. The current policy targets **`PickPlaceCounterToCabinet`** with PandaOmron: it uses public RGB images and State16, classical stereo, geometric/appearance heuristics, a closed-loop skill and native Control12. It does not use a neural network, an LLM at runtime, simulator object poses or success signals as policy inputs.

The full policy-to-evaluation path is implemented, but **has not yet been exercised in a live RoboCasa episode**. The grasp and placement heuristics, controller scaling and real success rate must be validated once simulator resources are available. A single pick-and-place task is supported; this is not a general solution for all Target50 tasks. Perception can fail for textureless or ambiguous objects, occlusions, unexpected colors, or cabinets that do not match its geometric cues; on uncertainty it stops rather than substituting privileged state. Collision avoidance and moving the base to extend reach are not implemented.

## Installation and tests

Python 3.11 or later is required. The package depends on NumPy and OpenCV; it does not install a simulator or SDK.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
python -m pytest
```

To additionally run the actual reference SDK against a local fake HTTP simulator (no GPU or assets required):

```sh
CASAHL_TEST_SDK=/path/to/robocasa_env_client.zip python -m pytest
# Optional: requires robosuite / MuJoCo, but no RoboCasa kitchen assets.
CASAHL_TEST_ROBOSUITE=1 MUJOCO_GL=egl python -m pytest
```

Tests cover robot-frame transforms, synthetic stereo reconstruction, Control12 limits, skill progression in a kinematic fixture, public-observation boundaries, failed perception, result identity and scoring. The SDK integration checks wire serialization, episode lifecycle and scoring; its fake simulator is not a physics validation. The optional robosuite `Lift` test uses a real PandaOmron physics environment to check end-effector translation direction, base-height stability and gripper opening/closing; it maps the installed controller's actual action slots and does not validate a RoboCasa kitchen task. The first visual development check used the public RGB and robot state from `target50-009-00`; this case is excluded from default held-out evaluation and scoring. No simulator object positions or success signal from that case were used as policy inputs.

## Observation and control assumptions

- Reference Target50 service: camera order left / wrist / right, upright uint8 RGB at 256×256, and finite native State16 at 20 Hz. Local Gym maps its public camera and robot state fields to that interface.
- Stereo calibration uses RoboCasa's default, **non-randomized** PandaOmron left/right cameras (60° vertical field of view), mounted on the mobile-base support. An image correspondence check rejects obviously inconsistent calibration, but does not prove metric accuracy. A different camera setup needs an explicit calibrated rig and validation.
- The native controller is PandaOmron `OSC_POSE`, base-frame delta input with configured translation/rotation output ranges 0.05 m / 0.5 rad per unit input. Control12 uses gripper -1/+1 and achieved-goal mode -1. The reference service's gripper and torso slots are checked before execution; recent robosuite versions can place them in a different order, which the local Gym wrapper handles. Translation and gripper response have been checked in a simplified robosuite physics environment; RoboCasa grasp geometry and collision behaviour are not yet verified.
- Object selection uses color cues when available and otherwise searches compact foreground candidates; an elevated wood-colored stereo region is used as a cabinet placement estimate. These cues are general image/geometry rules, not a guarantee of semantic recognition or a verified cabinet floor. The skill replans position from observations, tracks estimated geometry as the base pose changes, and has bounded timeouts and a failed-perception stop.

## Direct RoboCasa Gym run

Install RoboCasa, robosuite, MuJoCo and kitchen assets with the [official instructions](https://github.com/robocasa/robocasa#installation). The initial setup attempt used RoboCasa commit `8471065f52d088a0070d310c0d6ed599d099089e`, robosuite commit `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`, MuJoCo 3.3.1, NumPy 2.2.5 and Python 3.12.3. Official RoboCasa instructions recommend Python 3.11. Use compatible pinned versions and record actual asset, simulator and renderer versions for comparisons.

```sh
# Run using the Python environment containing both RoboCasa and CasaHL.
MUJOCO_GL=egl python -m casahl.cli probe --task PickPlaceCounterToCabinet \
  --split pretrain --seeds 0 --output outputs/gym-probe
MUJOCO_GL=egl python -m casahl.cli code --task PickPlaceCounterToCabinet \
  --split pretrain --seeds 0,1 --max-steps 1000 --output outputs/gym-code
```

Each invocation requires a new output directory. `summary.json` records versions, observations, configuration and episode results; `trace.jsonl` records actions and control-step results. The local runner stops on success, termination, truncation or its step limit. `random` is also available as a connectivity baseline. These local runs are not the frozen Target50 scoring protocol.

## Frozen Target50 evaluation

The batch harness uses the reference SDK and frozen case manifest, following the `innata-framework-inference` evaluation protocol. You need a running compatible simulator service, its token file and SDK zip, the frozen case manifest, and a baseline directory containing either `<case-id>/initial_metadata.json` with verified RGB hashes or the reference frozen `<case-id>/scene.json` and `observation.npz` files. For the latter, the scene and snapshot file hashes are checked against the manifest and scene metadata before deriving the RGB hash. The harness verifies task/case, camera order, 20 Hz, official horizon, synchronized RGB/State16, per-step success checks, frozen initial state and strict RGB hashes. It executes one action per control step until the official episode ends, and keeps the simulator success signal outside the policy.

First perform a bounded development smoke test. It produces a **partial diagnostic**, not a benchmark score:

```sh
python -m casahl.batch_eval \
  --sdk-zip "$CASA_ENV_SDK" --cases "$CASA_CASES" \
  --baseline-cases "$CASA_BASELINE_CASES" --env-url "$CASA_ENV_URL" \
  --token-file "$CASA_ENV_TOKEN_FILE" --output outputs/target50-smoke \
  --case target50-009-00 --include-development-cases --max-control-steps 32 --record-video
```

When the smoke test and simulator qualification pass, run the held-out candidates for the supported task:

```sh
python -m casahl.batch_eval \
  --sdk-zip "$CASA_ENV_SDK" --cases "$CASA_CASES" \
  --baseline-cases "$CASA_BASELINE_CASES" --env-url "$CASA_ENV_URL" \
  --token-file "$CASA_ENV_TOKEN_FILE" --output outputs/target50-cabinet
python -m casahl.score --cases "$CASA_CASES" \
  --results outputs/target50-cabinet --output outputs/target50-cabinet-score.json
```

`--dry-run` shows selection and fingerprints without contacting the service. `--num-shards N --shard-index I` distributes sorted cases; independent workers may share the output directory. `--resume` reuses only completed results with matching policy, runner, manifest, case, baseline, SDK and runtime fingerprints. Failures and partial runs are recorded separately and can be retried. The scorer refuses missing, partial, incompatible or differently fingerprinted results and reports success count, episode success rate, Wilson interval per task and task-weighted mean. Results exclude the development case by default and are labelled `held_out_candidates`; preserve a separate final test set if these results are used to tune the policy. Each trace includes policy latency and public-observation diagnostics, including estimated object/target positions and support scores, end-effector position, gripper gap, stage and commanded goal; the scores are heuristic and are not calibrated probabilities. Files and videos are local and ignored by Git.

The node-local simulator supervisor can start one reference simulator service per GPU. It requires a compatible simulator Python, the reference service module and frozen bootstrap. Configure the simulator's required EGL libraries and `PYTHONPATH` in the environment before starting it. `$SIM_RUN` must be a **new**, node-specific directory, and the ports must be available on that node:

```sh
python -m casahl.simulator_launcher --sim-python "$SIM_PYTHON" \
  --sim-cwd "$SIM_MODULE_CHECKOUT" --bootstrap "$FROZEN_BOOTSTRAP" \
  --gpu-count 8 --base-port 18520 --output "$SIM_RUN"
```

The supervisor stays in the foreground, warms the development case `target50-009-00` on each GPU sequentially and writes `$SIM_RUN/services.json` once all services are ready. It stops the services when interrupted or when a service fails. The bootstrap must perform strict frozen state and RGB checks; a health check alone does not establish that a simulator is compatible. Before starting eight services, run with `--gpu-count 1` and perform the bounded development smoke test above, including at least one control step. A successful fake-service test is not a substitute for this check. Renderer, simulator, asset and driver versions must be recorded and checked across nodes; they are not all captured by the scorer's result fingerprint.

To run multiple shards on each node, use the node-local launcher with one **already running and qualified** simulator service per worker. It does not start services, assign GPUs, or establish an inter-node process group. The services should each use a separate GPU, and the paths and CasaHL/SDK/runtime versions must match on both nodes. Confirm GPU availability before starting the services. For example, after supplying the actual local ports and token files on each node, run the following in Bash with a shared output directory:

```sh
# Set FIRST_SHARD=0 on the first node and FIRST_SHARD=8 on the second.
# This example assumes eight local services on ports 9000..9007; use your actual endpoints.
services=()
for gpu in {0..7}; do
  services+=(--service "http://127.0.0.1:$((9000 + gpu))" "$TOKEN_DIR/token-$gpu")
done
python -m casahl.parallel_eval --sdk-zip "$CASA_ENV_SDK" --cases "$CASA_CASES" \
  --baseline-cases "$CASA_BASELINE_CASES" --output "$SHARED_RESULTS" \
  --num-shards 16 --first-shard "$FIRST_SHARD" "${services[@]}" --dry-run
# Repeat without --dry-run after checking all shards and qualifying the services.
```

If the services were created with a compatible launcher that writes a `services.json` array, the repeated `--service` arguments can be replaced with `--services-file /path/to/services.json`. The file must list a unique nonnegative `slot` and GPU, `port`, `url` and `token_file` for each service. Slots must start at zero and be contiguous; slot `i` is assigned shard `FIRST_SHARD + i`. Relative token paths are resolved against the services file. Supply a different node-local file on each machine.

Each invocation waits for its local workers and prints the failed shard indices and a unique log directory under `$SHARED_RESULTS/_launcher/`, which contains per-shard logs and `summary.json`. It returns a nonzero exit status if any worker fails. Retry failed or interrupted workers with `--resume`; successful cases are reused only if their fingerprints still match. Run the scorer against the shared results after all shards on both nodes complete. A single-case smoke test should use one service and `--num-shards 1 --first-shard 0`, since an empty shard is an error. `--max-control-steps`, `--include-development-cases`, `--record-video` and `--case` have the same meaning as in the single-worker command.

For local setup or simulator errors, review `summary.json`; logs do not contain token values. A `.running` file prevents concurrent runs of a case; after an interrupted worker, verify no process owns it before removing the stale lock. If a step request fails, the harness closes the episode and records failure rather than silently replaying an uncertain action.
