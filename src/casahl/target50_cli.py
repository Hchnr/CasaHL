"""Run a short zero-action qualification probe through the reference SDK."""
import argparse
import json
from pathlib import Path
import sys

from .target50 import ZeroPolicy, load_cases, run_case


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-zip", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--initial-metadata", type=Path, required=True,
                        help="frozen case initial_metadata.json with RGB hashes")
    parser.add_argument("--env-url", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.max_steps < 1 or args.max_steps > 32:
        parser.error("qualification probes require 1-32 steps")
    cases = load_cases(args.cases)
    if args.case not in cases:
        parser.error("case is not in manifest")
    reference = json.loads(args.initial_metadata.read_text())
    if not reference.get("initial_state_verified") or not reference.get("rgb_sha256"):
        parser.error("initial metadata lacks a verified state or RGB hashes")
    sys.path.insert(0, str(args.sdk_zip.resolve(strict=True)))
    from robocasa_env_client.client import Client
    client = Client(args.env_url, token_file=args.token_file, timeout=600)
    args.output.mkdir(parents=True, exist_ok=False)
    output = {"policy": "zero_action_connectivity_probe", "case_id": args.case, "status": "started"}
    try:
        output.update(run_case(client, cases[args.case], ZeroPolicy(), reference["rgb_sha256"], args.max_steps))
    except Exception as exc:
        # Avoid printing endpoints or credentials embedded in transport errors.
        output.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        (args.output / "summary.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
