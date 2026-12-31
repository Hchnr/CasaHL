import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import pytest

from casahl.simulator_launcher import cpu_groups, gpu_devices, reserve_ports


def test_gpu_selection_respects_allocation():
    assert gpu_devices(2, environ={"CUDA_VISIBLE_DEVICES": "3,5,7"}) == ["3", "5"]
    assert gpu_devices(2, ["5", "3"], {"CUDA_VISIBLE_DEVICES": "3,5"}) == ["5", "3"]
    with pytest.raises(ValueError, match="outside"):
        gpu_devices(1, ["6"], {"CUDA_VISIBLE_DEVICES": "3,5"})
    with pytest.raises(ValueError, match="duplicate"):
        gpu_devices(2, environ={"CUDA_VISIBLE_DEVICES": "3,3"})


def test_ports_are_reserved_and_released():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    sockets = reserve_ports(port, 1)
    try:
        with pytest.raises(OSError):
            reserve_ports(port, 1)
    finally:
        for sock in sockets:
            sock.close()
    for sock in reserve_ports(port, 1):
        sock.close()


FAKE_SIM = '''\
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import os
import time
p=argparse.ArgumentParser()
for flag in ("bootstrap", "gpu", "slot", "port", "output-dir", "capacity", "warm-case"):
    p.add_argument("--"+flag, required=True)
a=p.parse_args()
out=Path(a.output_dir)
service=out.name.rsplit("-",1)[1]
(out / "observed.json").write_text(__import__("json").dumps({"slot": a.slot, "cpus": sorted(os.sched_getaffinity(0))}))
(out.parent / ("started-" + service)).touch()
if os.environ.get("FAKE_PARALLEL"):
    deadline=time.monotonic()+3
    while not (out.parent / ("started-" + ("1" if service == "0" else "0"))).exists():
        if time.monotonic() > deadline: raise SystemExit(7)
        time.sleep(.02)
with (out.parent / "events").open("a") as f: f.write("start " + a.slot + "\\n")
if a.slot == os.environ.get("FAIL_SLOT"):
    raise SystemExit(5)
if not os.environ.get("FAKE_PARALLEL") and service == "1" and not (out.parent / "simulator-0" / "token").exists():
    raise SystemExit(6)
(out / "token").write_text("private-test-token")
with (out.parent / "events").open("a") as f: f.write("ready " + a.slot + "\\n")
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/healthz" else 404)
        self.end_headers()
    def log_message(self, *args): pass
HTTPServer(("127.0.0.1", int(a.port)), Handler).serve_forever()
'''


def unused_consecutive_ports():
    for port in range(34000, 60000):
        try:
            sockets = reserve_ports(port, 2)
        except OSError:
            continue
        for sock in sockets:
            sock.close()
        return port
    raise RuntimeError("no available test ports")


def launch(tmp_path, fail_slot=None, extra=(), parallel=False):
    (tmp_path / "fake_sim.py").write_text(FAKE_SIM)
    (tmp_path / "bootstrap.py").touch()
    output = tmp_path / "output"
    port = unused_consecutive_ports()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    if fail_slot is not None:
        env["FAIL_SLOT"] = fail_slot
    if parallel:
        env["FAKE_PARALLEL"] = "1"
    process = subprocess.Popen(
        [sys.executable, "-m", "casahl.simulator_launcher", "--sim-python", sys.executable,
         "--sim-module", "fake_sim", "--sim-cwd", str(tmp_path), "--bootstrap", str(tmp_path / "bootstrap.py"),
         "--gpu-count", "2", "--base-port", str(port), "--output", str(output), "--startup-timeout", "5", *extra],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True,
    )
    return process, output, port


def test_sequential_ready_and_signal_cleanup(tmp_path):
    process, output, port = launch(tmp_path)
    try:
        deadline = time.monotonic() + 10
        while not (output / "services.json").exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (output / "services.json").exists()
        metadata = json.loads((output / "services.json").read_text())
        assert [(x["slot"], x["gpu"], x["port"]) for x in metadata] == [(0, "0", port), (1, "1", port + 1)]
        assert "private-test-token" not in json.dumps(metadata)
        assert (output / "events").read_text().splitlines() == ["start 0", "ready 0", "start 1", "ready 1"]
    finally:
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 143, stderr
    assert "private-test-token" not in stdout + stderr
    assert not (output / "services.json").exists()
    for sock in reserve_ports(port, 2):
        sock.close()


def test_failed_later_service_cleans_up_earlier_one(tmp_path):
    process, output, port = launch(tmp_path, fail_slot="1")
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode != 0
    assert "slot 1 exited" in stderr
    assert "private-test-token" not in stdout + stderr
    assert not (output / "services.json").exists()
    for sock in reserve_ports(port, 2):
        sock.close()


def test_existing_output_is_never_overwritten(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "services.json").write_text("existing run")
    process, _, port = launch(tmp_path)
    process.communicate(timeout=10)
    assert process.returncode != 0
    assert (output / "services.json").read_text() == "existing run"
    for sock in reserve_ports(port, 2):
        sock.close()


def test_cpu_groups_validate_capacity_and_affinity():
    assert cpu_groups(2, 3, 1, {2, 3, 4, 10, 11, 12}) == [[2, 3, 4], [10, 11, 12]]
    with pytest.raises(ValueError, match="at least"):
        cpu_groups(1, 2, 1, {0, 1})
    with pytest.raises(ValueError, match="Not enough"):
        cpu_groups(2, 3, 1, {0, 1, 2})
    with pytest.raises(ValueError, match="adjacent"):
        cpu_groups(1, 3, 1, {0, 2, 4})


def test_parallel_start_and_isolated_affinity(tmp_path):
    allowed = sorted(os.sched_getaffinity(0))
    try:
        expected = cpu_groups(2, 3, 1, allowed)
    except ValueError:
        pytest.skip("test needs six suitable CPUs")
    process, output, _ = launch(tmp_path, extra=("--parallel-start", "--cpus-per-service", "3"), parallel=True)
    try:
        deadline = time.monotonic() + 10
        while not (output / "services.json").exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.05)
        assert (output / "services.json").exists()
        metadata = json.loads((output / "services.json").read_text())
        assert [item["cpus"] for item in metadata] == expected
        observed = [json.loads((output / f"simulator-{slot}" / "observed.json").read_text()) for slot in range(2)]
        assert [item["cpus"] for item in observed] == expected
        assert [item["slot"] for item in observed] == ["0", "0"]
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=10)
    assert process.returncode == 143, stderr


def test_parallel_failure_cleans_up_other_service(tmp_path):
    process, output, port = launch(tmp_path, fail_slot="1", extra=("--parallel-start",), parallel=True)
    _, stderr = process.communicate(timeout=10)
    assert process.returncode != 0
    assert "slot 1 exited" in stderr
    assert not (output / "services.json").exists()
    for sock in reserve_ports(port, 2):
        sock.close()
