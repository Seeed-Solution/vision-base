"""Tests for vision_base.embed.Runtime (spec BASE-1 §8 M1.21, §6.13.1).

Uses tests/fake_runtime.py as the child; the ``native``-marked test runs the
real vb-runtime + synthetic backend via VB_RUNTIME_BIN.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from vision_base import embed
from vision_base.embed import Runtime, RuntimeGone
from vision_base.runtime_client import RuntimeError_
from vision_base.types import Event, FrameResult

FAKE = os.path.join(os.path.dirname(__file__), "fake_runtime.py")
FAKE_ARGV = [sys.executable, FAKE, "--ipc-fd", "{fd}"]


def make_rt(tmp_path, **kw):
    """from_config + fake runtime argv (no real vb-runtime on the host)."""
    rt = Runtime.from_config(write_config(tmp_path), **kw)
    rt._runtime_argv = list(FAKE_ARGV)
    return rt


def fake_env(**kw):
    env = {"FAKE_FPS": "20"}
    env.update(kw)
    return env


def set_env(env):
    saved = {}
    for k, v in env.items():
        saved[k] = os.environ.get(k)
        os.environ[k] = v
    return saved


def restore_env(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def write_config(tmp_path, *, extra=None, native_binary=None):
    cfg = {
        "schema": "vb.config/1", "device_id": "embed-dev-01",
        "backend": {"name": "synthetic", "model_path": "/models/m.onnx"},
    }
    if native_binary:
        cfg["native"] = {"binary": native_binary}
    cfg.update(extra or {})
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return str(p)


def wait_for(predicate, timeout_s=8.0, what="condition"):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    raise AssertionError(f"timeout waiting for {what}")


def collect(rt, n, timeout_s=8.0):
    out = []
    deadline = time.time() + timeout_s
    for item in rt.results(timeout_s=0.5):
        out.append(item)
        if len(out) >= n:
            return out
        if time.time() > deadline:
            break
    return out


# ------------------------------------------------------------------- factory


def test_from_config_partial_and_binary_precedence(tmp_path, monkeypatch):
    """from_config succeeds without mqtt/app; binary precedence in 4 cases."""
    monkeypatch.delenv("VB_RUNTIME_BIN", raising=False)
    # 4) default when neither arg, env nor config native.binary
    rt = Runtime.from_config(write_config(tmp_path))
    assert rt._runtime_argv[0] == "/opt/vb/bin/vb-runtime"
    # 3) config native.binary wins over default
    rt = Runtime.from_config(
        write_config(tmp_path, native_binary="/opt/custom/vb-runtime"))
    assert rt._runtime_argv[0] == "/opt/custom/vb-runtime"
    # 2) env VB_RUNTIME_BIN wins over config
    monkeypatch.setenv("VB_RUNTIME_BIN", "/env/vb-runtime")
    rt = Runtime.from_config(
        write_config(tmp_path, native_binary="/opt/custom/vb-runtime"))
    assert rt._runtime_argv[0] == "/env/vb-runtime"
    # 1) explicit binary argument wins over env
    rt = Runtime.from_config(
        write_config(tmp_path, native_binary="/opt/custom/vb-runtime"),
        binary="/arg/vb-runtime")
    assert rt._runtime_argv[0] == "/arg/vb-runtime"
    assert os.path.exists(rt._cfg_path)
    rt.stop()
    assert not os.path.exists(rt._cfg_path)


# -------------------------------------------------------------------- runtime


def test_results_alternate_frames_and_events(tmp_path):
    saved = set_env(fake_env(FAKE_FPS="15"))
    try:
        with make_rt(tmp_path, queue_size=64) as rt:
            rt.add_stream("cam-0", "fake://0")
            rt.add_stream("cam-1", "fake://1")
            items = collect(rt, 8, timeout_s=6)
            frames = [i for i in items if isinstance(i, FrameResult)]
            events = [i for i in items if isinstance(i, Event)]
            assert len(frames) >= 2 and len(events) >= 2
            # each stream's first event follows its first frame (fake sends
            # the tick right after the stream's first frame)
            first_frame = {}
            for i, item in enumerate(items):
                if isinstance(item, FrameResult):
                    first_frame.setdefault(item.stream_id, i)
            for item in events:
                if item.stream_id in first_frame:
                    assert items.index(item) > first_frame[item.stream_id]
    finally:
        restore_env(saved)


def test_frame_queue_drops_oldest_events_never_dropped(tmp_path):
    saved = set_env(fake_env(FAKE_FPS="200"))
    try:
        with make_rt(tmp_path, queue_size=4) as rt:
            rt.add_stream("cam-0", "fake://0")
            rt.add_stream("cam-1", "fake://1")
            time.sleep(1.5)          # flood the bounded frame queue
            items = collect(rt, 1000, timeout_s=2.0)
            events = [i for i in items if isinstance(i, Event)]
            assert len(events) == 2  # one per stream, never dropped
            assert rt.frames_dropped > 0
    finally:
        restore_env(saved)


def test_results_raises_runtime_gone_after_crash(tmp_path):
    saved = set_env(fake_env(FAKE_FPS="30", FAKE_CRASH_AFTER="1"))
    try:
        with make_rt(tmp_path) as rt:
            rt.add_stream("cam-0", "fake://0")
            # frames flow first, so the crash cannot win the race against them
            assert any(isinstance(item, FrameResult) for item in rt.results(timeout_s=3.0))
            # second control line crashes the fake child
            with pytest.raises((RuntimeGone, TimeoutError)):
                rt.remove_stream("cam-0", timeout_s=2.0)
            with pytest.raises(RuntimeGone):
                for _ in rt.results(timeout_s=3.0):
                    pass
    finally:
        restore_env(saved)


def test_context_manager_stops_child(tmp_path):
    saved = set_env(fake_env(FAKE_FPS="20"))
    rt = None
    try:
        with make_rt(tmp_path) as rt:
            rt.add_stream("cam-0", "fake://0")
            assert rt._client is not None and rt._client.proc is not None
        assert rt._client is None
    finally:
        restore_env(saved)


def test_snapshot_and_configure_analyzer(tmp_path):
    saved = set_env(fake_env(FAKE_FPS="20"))
    try:
        with make_rt(tmp_path) as rt:
            rt.add_stream("cam-0", "fake://0")
            applied = rt.configure_analyzer("cam-0", "zone",
                                            {"zones": []})
            assert applied.get("name") == "zone"
            jpeg = rt.snapshot("cam-0")
            assert jpeg.startswith(b"\xff\xd8")
    finally:
        restore_env(saved)


@pytest.mark.native
@pytest.mark.skipif(not os.environ.get("VB_RUNTIME_BIN"),
                    reason="needs VB_RUNTIME_BIN")
def test_real_runtime_synthetic(tmp_path):
    with Runtime.from_config(write_config(tmp_path)) as rt:
        rt.add_stream("cam-0", "synthetic://?w=320&h=240&fps=15&boxes=2")
        items = collect(rt, 20, timeout_s=3.0)
        frames = [i for i in items if isinstance(i, FrameResult)]
        assert len(frames) >= 20


# ------------------------------------------------------------- review item 7


def test_failed_add_rolls_back_the_stream_id(tmp_path):
    """Review item 7: a rejected add must not reserve the stream_id."""
    from vision_base.runtime_client import RuntimeError_
    saved = set_env(fake_env(FAKE_REJECT_STREAM="cam-x"))
    rt = make_rt(tmp_path)
    try:
        rt.start()
        with pytest.raises(RuntimeError_) as excinfo:
            rt.add_stream("cam-x", "fake://1")
        assert "synthetic rejection" in str(excinfo.value)
        assert "cam-x" not in rt._contexts
        # the id is free again: the second attempt reaches the runtime again
        with pytest.raises(RuntimeError_) as second:
            rt.add_stream("cam-x", "fake://1")
        assert "synthetic rejection" in str(second.value)
        assert "duplicate" not in str(second.value)
    finally:
        rt.stop()
        restore_env(saved)


def test_remove_stream_releases_the_mapping(tmp_path):
    """Review item 7: a successful remove frees the stream_id and its index."""
    saved = set_env(fake_env(FAKE_FPS="20"))
    rt = make_rt(tmp_path)
    try:
        rt.start()
        rt.add_stream("cam-0", "fake://0")
        idx = rt._contexts["cam-0"]
        rt.remove_stream("cam-0")
        assert "cam-0" not in rt._contexts
        assert idx not in rt._ids and idx not in rt._analyzers
        # re-adding the same stream_id works (a new index is allocated)
        rt.add_stream("cam-0", "fake://0")
        assert rt._contexts["cam-0"] != idx
    finally:
        rt.stop()
        restore_env(saved)


def test_refused_configure_leaves_the_stream_alone(tmp_path):
    saved = set_env(fake_env())
    try:
        with make_rt(tmp_path) as rt:
            rt.add_stream("cam-0", "fake://0",
                          analyzers=[{"name": "zone", "config": {"z": 1}}])
            with pytest.raises(RuntimeError_):
                rt.configure_analyzer("cam-0", "zone", {"fake": "reject"})
            assert rt._analyzers[0] == [{"name": "zone", "config": {"z": 1}}]
            with rt._cv:                        # only frames from now on count
                rt._items.clear()
                rt._frame_count = 0
            assert len(collect(rt, 3)) == 3
    finally:
        restore_env(saved)


@pytest.mark.parametrize("stuck", ["", "1"])
def test_oversize_frame_ends_results_with_runtime_gone(tmp_path, stuck):
    saved = set_env(fake_env(FAKE_OVERSIZE="1", FAKE_STUCK=stuck))
    try:
        with make_rt(tmp_path) as rt:
            rt.add_stream("cam-0", "fake://0")
            with pytest.raises(RuntimeGone):
                rt.snapshot("cam-0")
            with pytest.raises(RuntimeGone):
                for _ in rt.results(timeout_s=10.0):
                    pass
            assert rt._client.proc.returncode is not None
    finally:
        restore_env(saved)


@pytest.mark.parametrize("binary", ["fake", pytest.param("real", marks=[
    pytest.mark.native, pytest.mark.skipif(not os.environ.get("VB_RUNTIME_BIN"),
                                           reason="needs VB_RUNTIME_BIN")])])
def test_interrupted_start_leaves_nothing(tmp_path, monkeypatch, binary):
    """SIGINT once the client has started but the Runtime does not hold it yet."""
    clients = []

    class Interrupted(embed.RuntimeClient):
        def start(self, *args):
            clients.append(self)
            super().start(*args)
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(10)

    monkeypatch.setattr(embed, "RuntimeClient", Interrupted)
    rt = make_rt(tmp_path)
    if binary == "real":
        rt._runtime_argv[:] = [os.environ["VB_RUNTIME_BIN"], "--ipc-fd", "{fd}"]
    fds = len(os.listdir("/proc/self/fd"))
    with pytest.raises(KeyboardInterrupt):
        rt.start()
    assert rt._client is None
    assert clients[0].proc.returncode is not None
    assert not clients[0]._reader.is_alive()
    assert len(os.listdir("/proc/self/fd")) == fds
    rt.stop()


def start_in_thread(rt):
    """(thread, results): results gets the hello or the exception."""
    results = []

    def run():
        try:
            results.append(rt.start())
        except BaseException as exc:
            results.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, results


@pytest.mark.parametrize("held", ["popen", "return"])
@pytest.mark.parametrize("stop", [False, True])
def test_one_start_at_a_time_and_stop_reaches_it(tmp_path, monkeypatch, held, stop):
    """start() is held while the child is created, or after its hello but before
    the Runtime holds the client."""
    reached, release, children = threading.Event(), threading.Event(), []
    real_popen, real_client = subprocess.Popen, embed.RuntimeClient

    def hold(where):
        if where == held:
            reached.set()
            assert release.wait(20)

    def popen(*args, **kwargs):
        children.append(real_popen(*args, **kwargs))
        hold("popen")
        return children[-1]

    class Client(real_client):
        def start(self, *args):
            hello = super().start(*args)
            hold("return")
            return hello

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(embed, "RuntimeClient", Client)
    rt = make_rt(tmp_path)
    fds = len(os.listdir("/proc/self/fd"))
    t, results = start_in_thread(rt)
    assert reached.wait(10)
    with pytest.raises(RuntimeError, match="already started"):
        rt.start()                          # and the first one is not disturbed
    if stop:
        rt.stop()
        if held == "popen":                 # ends without waiting for Popen
            t.join(5)
            assert not t.is_alive()
    release.set()
    t.join(10)
    assert not t.is_alive() and len(children) == 1
    if stop:
        assert type(results[0]) is RuntimeGone
    else:
        assert results[0].backend == "fake"
        with pytest.raises(RuntimeError, match="already started"):
            rt.start()
        assert rt._client.proc.poll() is None
        rt.stop()
    assert rt._client is None and rt._starting is None
    wait_for(lambda: children[0].returncode is not None, what="child collected")
    wait_for(lambda: len(os.listdir("/proc/self/fd")) == fds, what="descriptors")
    assert not [x for x in threading.enumerate() if x.name == "vb-runtime-reader"]
