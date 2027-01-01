"""docker/smoke-echo.sh and tools/check_compat.py must not report success by accident."""
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_compat  # noqa: E402

# Stands in for docker; $PROBE says how the broker probe behaves.
DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$CALLS"
case "$*" in
  "run --rm"*) for s in cam-a cam-b; do for _ in $(seq 20); do echo "\"vb.frame/1\" \"$s\""; done; done; exit 124 ;;
  *mosquitto_pub*)
    [ "$PROBE" != hang ] || exec sleep 60
    if [ "$PROBE" = late ] && [ "$(grep -c mosquitto_pub "$CALLS")" -ge 3 ]; then exit 0; fi
    echo "Error: Connection refused" >&2; exit 1 ;;
  *mosquitto_sub*) for _ in 1 2 3; do echo '"detections":[{'; done ;;
  logs*) echo "broker log line" ;;
esac
"""


def smoke(tmp_path, probe, limit):
    """(exit status, stderr, docker calls, seconds) of the smoke test with a stand-in docker."""
    for name, text in (("docker", DOCKER), ("curl", "#!/bin/sh\necho '\"status\":\"ok\"'\n")):
        (tmp_path / name).write_text(text)
        (tmp_path / name).chmod(0o755)
    calls = tmp_path / "calls"
    started = time.monotonic()
    result = subprocess.run(["bash", ROOT / "docker/smoke-echo.sh", "image"], capture_output=True, text=True, timeout=60,
                            env=os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "CALLS": str(calls),
                                              "PROBE": probe, "SMOKE_BROKER_WAIT": str(limit)})
    return result.returncode, result.stderr, calls.read_text(), time.monotonic() - started


def test_smoke_waits_for_a_late_broker(tmp_path):
    status, stderr, calls, _ = smoke(tmp_path, "late", 20)
    assert status == 0, stderr
    lines = calls.splitlines()
    app = next(i for i, line in enumerate(lines) if "-app --network host" in line)
    assert sum("mosquitto_pub" in line for line in lines[:app]) == 3
    assert not any("mosquitto_pub" in line for line in lines[app:])


@pytest.mark.parametrize("probe, reason", [
    ("refuse", "last probe exited 1: Error: Connection refused"), ("hang", "last probe exited 124:")])
def test_smoke_stops_when_the_broker_never_answers(tmp_path, probe, reason):
    status, stderr, calls, seconds = smoke(tmp_path, probe, 1)
    assert status == 1 and seconds < 30      # a hanging probe would take 60
    assert reason in stderr and "broker log line" in stderr
    assert "-app --network host" not in calls and "mosquitto_sub" not in calls


def install(prefix, version):
    directory = prefix / "lib/cmake/vb"
    directory.mkdir(parents=True)
    (directory / "vbConfig.cmake").write_text("")
    (directory / "vbConfigVersion.cmake").write_text(
        f'set(PACKAGE_VERSION "{version}")\nif(PACKAGE_FIND_VERSION VERSION_EQUAL PACKAGE_VERSION)\n'
        "  set(PACKAGE_VERSION_COMPATIBLE TRUE)\n  set(PACKAGE_VERSION_EXACT TRUE)\nendif()\n")
    return str(directory)


def test_another_installation_does_not_answer(tmp_path):
    wanted, other = tmp_path / "wanted", tmp_path / "other"
    directory = install(wanted, "0.2.1")
    install(other, "0.2.0")
    env = {"CMAKE_PREFIX_PATH": other}
    assert check_compat.find_vb(tmp_path / "p", "0.2.1 EXACT", wanted, **env) == ("1", "0.2.1", directory)
    assert check_compat.find_vb(tmp_path / "p", "0.2.0 EXACT", wanted, **env)[0] == "0"
    assert check_compat.find_vb(tmp_path / "p", "0.2.0 EXACT", other)[:2] == ("1", "0.2.0")    # it is a valid package
