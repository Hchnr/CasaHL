# CasaHL

CasaHL is an experimental non-neural policy and evaluation harness for RoboCasa. It currently supports PandaOmron **`PickPlaceCounterToCabinet`**. The policy receives public RGB frames, State16 and the instruction. It uses classical vision and closed-loop control, with no runtime neural model, LLM, simulator object poses or success signal.

The [progress table](docs/progress.md) records four rounds of frozen evaluation and native development runs. On 49 fixed cases the initial policy scored **0/49**. Versions 3 and 4 both scored **9/49 (18.37%)**. This covers one of the 50 tasks. The repeated cases serve as a version comparison. Performance varies with scene, and the policy can lose the object, miss the cabinet opening or fail to reach a stable grasp. The base stays stationary. There is no general collision planner.

## Installation and tests

Python 3.11 or later is required. Install the simulator and reference SDK separately from the NumPy and OpenCV dependencies.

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
- The native controller is PandaOmron `OSC_POSE`, base-frame delta input with configured translation/rotation output ranges 0.05 m / 0.5 rad per unit input. Control12 uses gripper -1/+1 and achieved-goal mode -1. The reference service's gripper and torso slots are checked before execution; recent robosuite versions can place them in a different order, which the local Gym wrapper handles. The skill uses torso control to reach the upper shelf while keeping the mobile base stationary.
- Object selection uses stereo region matching, optional color cues from the instruction and a wrist-view consistency check. Depth and countertop geometry help locate an elevated cabinet opening. Ambiguous detections can stop the policy. During approach the policy limits estimate drift, tracks the object in world coordinates, then holds its estimate during finger occlusion.
- If the fingers stop descending close to a centered target, the controller can try closing at the measured height. Finger gap and its stability provide a grasp estimate. The controller retracts under the cabinet lip, raises the torso, inserts the object and opens the fingers. An inferred grasp can still slip or be empty.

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

### Two nodes with eight GPUs each

Configure the simulator's EGL libraries and `PYTHONPATH` on both nodes. Use the same simulator, renderer, assets, SDK, runtime and policy versions. Set `SIM_RUN` to a new node-specific directory and `SHARED_RESULTS` to the same new shared directory on both nodes. Confirm GPU availability and qualify one service with the bounded smoke test before scaling up.

Start a foreground supervisor on each node. The example allocates ten CPU cores per service and up to four environments per GPU. It requires Linux `taskset` and 80 available logical CPUs with suitable contiguous groups on each node.

```sh
python -m casahl.simulator_launcher --sim-python "$SIM_PYTHON" \
  --sim-cwd "$SIM_MODULE_CHECKOUT" --bootstrap "$FROZEN_BOOTSTRAP" \
  --gpu-count 8 --base-port 18520 --output "$SIM_RUN" \
  --parallel-start --capacity 4 --cpus-per-service 10
```

Each service warms `target50-009-00`. The supervisor writes `$SIM_RUN/services.json` after all services are ready and stops them on interruption or service failure. The frozen bootstrap must validate the initial state and RGB. Omit `--parallel-start` for sequential warm-up on slow shared storage. Renderer, simulator and asset versions need separate verification outside the score fingerprint.

In another shell on each node, run 25 shards on the first node and 24 on the second. The launcher assigns local shards to the services in round-robin order. Set `--workers-per-service` within the simulator's capacity. The default is one. This is independent simulation with no distributed training process group.

```sh
# Node 0 uses FIRST_SHARD=0 and LOCAL_SHARDS=25.
# Node 1 uses FIRST_SHARD=25 and LOCAL_SHARDS=24.
python -m casahl.parallel_eval --sdk-zip "$CASA_ENV_SDK" --cases "$CASA_CASES" \
  --baseline-cases "$CASA_BASELINE_CASES" --output "$SHARED_RESULTS" \
  --services-file "$SIM_RUN/services.json" --num-shards 49 \
  --first-shard "$FIRST_SHARD" --local-shards "$LOCAL_SHARDS" \
  --workers-per-service 4 --dry-run
# Repeat without --dry-run after verifying disjoint shard assignments.
```

After both launchers finish, run the following once on the shared results. The [progress table](docs/progress.md#复核与追加) documents how to append a row.

```sh
python -m casahl.score --cases "$CASA_CASES" --results "$SHARED_RESULTS" \
  --output "$SHARED_RESULTS/score.json"
python scripts/progress.py "$SHARED_RESULTS" --cases "$CASA_CASES"
```

For externally managed services, replace `--services-file` with one `--service URL TOKEN_FILE` per distinct endpoint. A service manifest must list a unique slot, GPU, port, URL and token file for each service. Slots start at zero and must be contiguous. Relative token paths resolve against the services file.

Each invocation waits for its local workers and prints the failed shard indices and a unique log directory under `$SHARED_RESULTS/_launcher/`, which contains per-shard logs and `summary.json`. It returns a nonzero exit status if any worker fails. Retry failed or interrupted workers with `--resume`; successful cases are reused only if their fingerprints still match. A single-case smoke test should use one service and `--num-shards 1 --first-shard 0`, since an empty shard is an error. `--max-control-steps`, `--include-development-cases`, `--record-video` and `--case` have the same meaning as in the single-worker command.

For local setup or simulator errors, review `summary.json`; logs do not contain token values. A `.running` file prevents concurrent runs of a case; after an interrupted worker, verify no process owns it before removing the stale lock. If a step request fails, the harness closes the episode and records failure rather than silently replaying an uncertain action.
