"""At the handshake, patch versions mix; 0.3.0 and 0.2.x refuse each other.

tools/check_compat.py repeats the refusals with the real 0.2.0 and 0.2.1.
"""
import os
import sys

import pytest

import vision_base
from vision_base.runtime_client import RuntimeClient, RuntimeError_

FAKE = os.path.join(os.path.dirname(__file__), "fake_runtime.py")


def start(monkeypatch, package, runtime):
    monkeypatch.setattr(vision_base, "__version__", package)
    monkeypatch.setenv("FAKE_VERSION", runtime)
    callbacks = dict.fromkeys(("on_frame", "on_event", "on_stats", "on_state", "on_exit"), lambda *_: None)
    client = RuntimeClient([sys.executable, FAKE, "--ipc-fd", "{fd}"], "unused.json", **callbacks)
    try:
        return client.start(5.0).runtime_version
    finally:
        client.kill()


@pytest.mark.parametrize("package, runtime", [
    ("0.2.0", "0.2.1"), ("0.2.1", "0.2.0"), ("0.3.0", "0.3.0"), ("0.3.0", "0.3.0-fake"),
    ("0.3.0", "0.3.1"), ("0.3.1", "0.3.0")])
def test_patch_versions_mix(monkeypatch, package, runtime):
    assert start(monkeypatch, package, runtime) == runtime


@pytest.mark.parametrize("package, runtime", [
    ("0.3.0", "0.2.0"), ("0.3.0", "0.2.1"), ("0.2.0", "0.3.0"), ("0.2.1", "0.3.0"),
    ("0.3.0", "0.4.0"), ("0.3.0", "1.3.0")])
def test_other_minor_or_major_is_refused(monkeypatch, package, runtime):
    with pytest.raises(RuntimeError_, match="major.minor mismatch"):
        start(monkeypatch, package, runtime)
