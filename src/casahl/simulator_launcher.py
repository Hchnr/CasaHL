"""Start and supervise one local frozen RoboCasa simulator per GPU."""

import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


def gpu_devices(count, requested=None, environ=None):
    """Return physical GPU indices; respect CUDA_VISIBLE_DEVICES when supplied."""
    environ = os.environ if environ is None else environ
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    if requested:
        devices = [str(device) for device in requested]
    elif visible is not None:
        devices = [device.strip() for device in visible.split(",") if device.strip()]
    else:
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
        ).splitlines()
    resolved = []
    for device in devices:
        if not device.isdigit():
            if device == "-1":
                raise ValueError("No GPUs are visible")
            device = subprocess.check_output(
                ["nvidia-smi", "-i", device, "--query-gpu=index", "--format=csv,noheader"], text=True
            ).strip()
        if not device.isdigit():
            raise ValueError("Each GPU must resolve to one physical index")
        resolved.append(str(int(device)))
    if len(set(resolved)) != len(resolved) or len(resolved) < count:
        raise ValueError("Insufficient GPUs or duplicate GPU indices")
    # Explicit selection is an override; it must not escape an existing scheduler allocation.
    if requested and visible is not None:
        allowed = gpu_devices(len([v for v in visible.split(',') if v.strip()]), environ=environ)
        if not set(resolved).issubset(allowed):
            raise ValueError("Requested GPU is outside CUDA_VISIBLE_DEVICES")
    return resolved[:count]


def cpu_groups(count, size, capacity, allowed=None):
    """Split the current Linux affinity into disjoint wrapper-compatible groups."""
    if size < capacity * 2 + 1:
        raise ValueError("cpus-per-service must be at least 2 * capacity + 1")
    if allowed is None:
        allowed = os.sched_getaffinity(0)
    available = sorted(allowed)
    if len(available) < count * size:
        raise ValueError("Not enough CPUs in the current affinity for all services")
    groups = [available[i * size:(i + 1) * size] for i in range(count)]
    for group in groups:
        # The reference wrapper reserves max(affinity) for HTTP, and needs
        # 2 * capacity adjacent CPUs for its workers.
        worker_cpus = set(group[:-1])
        if not any(set(range(cpu, cpu + 2 * capacity)) <= worker_cpus for cpu in worker_cpus):
            raise ValueError("CPU group lacks adjacent worker CPUs required by simulator wrapper")
    return groups


def reserve_ports(start, count):
    """Hold all ports until their respective processes are about to start."""
    if count < 1 or start < 1 or start + count - 1 > 65535:
        raise ValueError("Invalid GPU count or port range")
    sockets = []
    try:
        for port in range(start, start + count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(sock)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            sock.listen(1)
    except BaseException:
        for sock in sockets:
            sock.close()
        raise
    return sockets


def wait_until_ready(services, timeout, interval=0.5):
    """Require both a healthy HTTP service and its newly-created token file."""
    deadline = time.monotonic() + timeout
    opener = build_opener(ProxyHandler({}))
    pending = list(services)
    while pending:
        # A service that was already healthy can still die while a peer warms.
        for service in services:
            if service["process"].poll() is not None:
                raise RuntimeError(f"Simulator slot {service['slot']} exited; inspect its log")
        for service in pending[:]:
            try:
                with opener.open(service["url"] + "/healthz", timeout=2) as response:
                    healthy = response.status == 200
            except (OSError, URLError, TimeoutError):
                healthy = False
            if healthy and service["token_file"].is_file():
                if service["process"].poll() is not None:
                    raise RuntimeError(f"Simulator slot {service['slot']} exited; inspect its log")
                pending.remove(service)
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError("Simulators did not become ready; inspect their logs")
            time.sleep(min(interval, max(0, deadline - time.monotonic())))
    # A ready simulator can fail while another is still warming.
    if any(service["process"].poll() is not None for service in services):
        raise RuntimeError("A simulator exited during startup; inspect its log")


def stop_services(services, grace=5):
    """Terminate the entire process group, including spawned simulator workers."""
    for service in services:
        try:
            os.killpg(service["process"].pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace
    for service in services:
        try:
            service["process"].wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # A server may have exited while its descendants remain alive.
    for service in services:
        try:
            os.killpg(service["process"].pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        service["process"].wait()
        service["log"].close()


def run(args):
    if args.startup_timeout <= 0:
        raise ValueError("startup timeout must be positive")
    if not args.sim_python.is_absolute() or not args.sim_python.is_file() or not os.access(args.sim_python, os.X_OK):
        raise ValueError("simulator Python must be an executable absolute path")
    if not args.bootstrap.is_file():
        raise ValueError("bootstrap does not exist")
    if args.sim_cwd and not args.sim_cwd.is_dir():
        raise ValueError("simulator working directory does not exist")
    devices = gpu_devices(args.gpu_count, args.gpu)
    groups = None
    taskset = None
    if args.cpus_per_service is not None:
        if not hasattr(os, "sched_getaffinity"):
            raise ValueError("CPU affinity requires Linux sched_getaffinity")
        groups = cpu_groups(args.gpu_count, args.cpus_per_service, args.capacity)
        taskset = shutil.which("taskset")
        if not taskset:
            raise ValueError("CPU affinity requires taskset")
    reservations = reserve_ports(args.base_port, args.gpu_count)
    services = []
    previous_mask = os.umask(0o077)
    created_output = False
    try:
        # A fresh directory rules out accepting a stale token from an older run.
        args.output.mkdir(parents=True, exist_ok=False)
        created_output = True
        for slot, device in enumerate(devices):
            port = args.base_port + slot
            directory = args.output / f"simulator-{slot}"
            directory.mkdir()
            log = (args.output / f"simulator-{slot}.log").open("x")
            command = [str(args.sim_python), "-m", args.sim_module,
                       "--bootstrap", str(args.bootstrap.resolve()), "--gpu", device,
                       "--slot", str(0 if groups is not None else slot), "--port", str(port),
                       "--output-dir", str(directory.resolve()), "--capacity", str(args.capacity),
                       "--warm-case", args.warm_case]
            if groups is not None:
                command = [taskset, "-c", ",".join(map(str, groups[slot]))] + command
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = device
            reservations[slot].close()
            try:
                process = subprocess.Popen(command, cwd=args.sim_cwd, env=environment,
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
            except BaseException:
                log.close()
                raise
            services.append({"slot": slot, "gpu": device, "port": port,
                             "url": f"http://127.0.0.1:{port}", "token_file": directory / "token",
                             "process": process, "log": log, "cpus": groups[slot] if groups is not None else None})
            # Sequential startup reduces shared-storage pressure by default.
            if not args.parallel_start:
                wait_until_ready(services, args.startup_timeout)
        if args.parallel_start:
            wait_until_ready(services, args.startup_timeout)
        metadata = [{"slot": s["slot"], "gpu": s["gpu"], "port": s["port"], "url": s["url"],
                     "token_file": str(s["token_file"].resolve()), "cpus": s["cpus"]} for s in services]
        temporary = args.output / "services.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary.replace(args.output / "services.json")
        print(json.dumps({"status": "ready", "services": metadata}), flush=True)
        while True:
            for service in services:
                code = service["process"].poll()
                if code is not None:
                    raise RuntimeError(f"Simulator slot {service['slot']} exited with status {code}")
            time.sleep(0.5)
    finally:
        for sock in reservations:
            sock.close()
        stop_services(services)
        if created_output:
            (args.output / "services.json").unlink(missing_ok=True)
        os.umask(previous_mask)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-python", type=Path, required=True)
    parser.add_argument("--sim-module", default="cosmos_framework.scripts.serve_robocasa_simulator")
    parser.add_argument("--sim-cwd", type=Path)
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--gpu-count", type=int, required=True)
    parser.add_argument("--gpu", action="append", help="Physical GPU index or UUID; repeat once per GPU")
    parser.add_argument("--base-port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--capacity", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--warm-case", default="target50-009-00")
    parser.add_argument("--parallel-start", action="store_true", help="Start all simulators before waiting for readiness")
    parser.add_argument("--cpus-per-service", type=int, help="Pin each simulator to a disjoint CPU group")
    parser.add_argument("--startup-timeout", type=float, default=600)
    args = parser.parse_args(argv)
    if args.gpu_count < 1 or (args.gpu and len(args.gpu) != args.gpu_count):
        parser.error("gpu-count must be positive and match the number of explicit --gpu values")

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        run(args)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
