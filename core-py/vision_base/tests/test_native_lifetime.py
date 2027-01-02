"""How long a real vb-runtime lives: it must survive the thread that started
it, and must not survive the process. Run with VB_RUNTIME_BIN.

The fake runtime cannot show this: PR_SET_PDEATHSIG is set by vb-runtime.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from vision_base import runtime_client
from vision_base.embed import Runtime
from vision_base.hooks import EchoApp
from vision_base.runtime_client import RuntimeClient, RuntimeGone
from vision_base.shard import Shard
from vision_base.types import FrameResult, StreamSpec

BIN = os.environ.get("VB_RUNTIME_BIN", "")
pytestmark = [pytest.mark.native,
              pytest.mark.skipif(not BIN, reason="needs VB_RUNTIME_BIN")]
URL = "synthetic://?w=320&h=240&fps=20"


class CountingApp(EchoApp):
    wants_frames = True
    frames = 0

    def on_frame(self, ctx, res):
        self.frames += 1
        return []


class NoPublisher:
    def submit(self, *args, **kwargs):
        pass


def start_shard(state_dir, app=None) -> Shard:
    shard = Shard(0, app or CountingApp(), NoPublisher(),
                  runtime_argv=[BIN, "--ipc-fd", "{fd}"],
                  runtime_cfg={"backend": {"name": "synthetic"}},
                  state_dir=str(state_dir), topic_root="vb",
                  restart_backoff_s=0.2, hello_timeout_s=10.0)
    shard.start()
    shard.add_stream(StreamSpec("cam", URL))
    return shard


def wait_for(predicate, what, timeout_s=20.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, f"timeout waiting for {what}"
        time.sleep(0.02)


def crash_and_wait(shard: Shard):
    """SIGKILL the runtime; returns the client that replaced it."""
    old = shard._client
    os.kill(old.pid, signal.SIGKILL)
    wait_for(lambda: shard._client not in (None, old), "a new runtime")
    return shard._client


def running(pid: int) -> bool:
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rpartition(")")[2].split()[0] != "Z"


def test_one_crash_is_one_restart(tmp_path):
    app = CountingApp()
    shard = start_shard(tmp_path, app)
    try:
        for crashes in (1, 2):
            wait_for(lambda: app.frames, "frames")
            client = crash_and_wait(shard)
            end = time.monotonic() + 4.0
            while time.monotonic() < end:
                seen = app.frames
                time.sleep(0.5)
                assert shard._client is client and client.proc.poll() is None
                wait_for(lambda: app.frames > seen, "more frames", 5.0)
            assert shard.runtime_restarts == crashes
    finally:
        shard.stop()
    assert client.proc.returncode == 0


def test_embedded_runtime_outlives_the_thread_that_started_it(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "schema": "vb.config/1", "device_id": "dev",
        "backend": {"name": "synthetic", "model_path": "/models/m.onnx"}}))
    rt = Runtime.from_config(str(config), binary=BIN)
    errors = []

    def start():
        try:
            rt.start()
        except BaseException as exc:
            errors.append(exc)

    starter = threading.Thread(target=start)
    starter.start()
    starter.join(15)
    assert not starter.is_alive() and errors == []
    try:
        rt.add_stream("cam", URL)
        window_end = time.monotonic() + 1.5
        late = None
        for item in rt.results(timeout_s=5.0):      # RuntimeGone if it died
            if isinstance(item, FrameResult) and time.monotonic() > window_end:
                late = item
                break
        assert late is not None and late.detections
        assert rt._client.proc.poll() is None
    finally:
        rt.stop()


@pytest.mark.parametrize("faults, cancel, broken_log", [
    ("wait", True, False), ("wait", True, True),
    ("close-1", True, False), ("close-2", True, False),
    ("close-1 close-2", True, True), ("close-1 close-2 wait", False, True)])
def test_a_failing_cleanup_does_not_harm_the_others(
        faults, cancel, broken_log, tmp_path, monkeypatch):
    """All of them die with the thread that started them, so it must survive.
    close-1 is the child's end of the connection, close-2 is ours."""
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps({"backend": {"name": "synthetic"}}))

    def make_client():
        return RuntimeClient([BIN, "--ipc-fd", "{fd}"], str(config),
                             on_frame=ignore, on_event=ignore, on_stats=ignore,
                             on_state=ignore, on_exit=ignore)

    def ignore(*args):
        pass

    healthy, faulty, later = make_client(), make_client(), make_client()
    healthy.start()
    created, release, children = threading.Event(), threading.Event(), []
    real_popen = subprocess.Popen

    def popen(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        real_wait = child.wait

        def wait(timeout=None):
            real_wait(timeout)
            raise OSError("wait failed")

        if "wait" in faults:
            child.wait = wait
        children.append(child)
        created.set()
        assert release.wait(20)
        return child

    closed = []
    real_close = socket.socket.close

    def close(sock):
        real_close(sock)
        if threading.current_thread() is spawner:
            closed.append(sock)
            if f"close-{len(closed)}" in faults:
                raise OSError(f"close-{len(closed)} failed")

    spawner = next(t for t in threading.enumerate()
                   if t.name == "vb-runtime-spawner")
    handler = logging.FileHandler(tmp_path / "missing" / "x.log", delay=True)
    fds = len(os.listdir("/proc/self/fd"))
    errors = []

    def start():
        try:
            faulty.start()
        except Exception as exc:
            errors.append(exc)

    if broken_log:
        runtime_client.log.addHandler(handler)
    try:
        with monkeypatch.context() as m:
            m.setattr(subprocess, "Popen", popen)
            m.setattr(socket.socket, "close", close)
            t = threading.Thread(target=start, daemon=True)
            t.start()
            assert created.wait(10)
            if cancel:
                faulty.kill()
            release.set()
            t.join(10)
            assert not t.is_alive() and len(errors) == 1
            if cancel:
                assert type(errors[0]) is RuntimeGone
            else:
                assert str(errors[0]) == "close-1 failed"   # not a later one
            wait_for(lambda: children[0].returncode is not None, "collection")
            gc.collect()                        # errors still holds its traceback
            wait_for(lambda: len(os.listdir("/proc/self/fd")) == fds, "close")
        starter = threading.Thread(target=later.start, daemon=True)
        starter.start()
        starter.join(15)
        assert not starter.is_alive() and later.hello is not None
        time.sleep(0.3)
        assert healthy.proc.poll() is None and later.proc.poll() is None
        assert spawner.is_alive()
        assert [t for t in threading.enumerate()
                if t.name == "vb-runtime-spawner"] == [spawner]
    finally:
        runtime_client.log.removeHandler(handler)
        healthy.kill()
        later.kill()


@pytest.mark.parametrize("restarted", [False, True])
def test_runtime_does_not_outlive_a_killed_parent(tmp_path, restarted):
    """The parent's socket stays open in another process, so the end of the
    connection cannot be what stops the runtime."""
    parent = subprocess.Popen(
        [sys.executable, __file__, str(tmp_path), str(int(restarted))],
        stdout=subprocess.PIPE, text=True)
    holder = 0
    try:
        runtime, holder = map(int, parent.stdout.readline().split())
        assert running(runtime) and running(holder)
        parent.kill()
        parent.wait(10)
        wait_for(lambda: not running(runtime), "the runtime to exit", 10.0)
        assert running(holder)
    finally:
        parent.kill()
        parent.wait(10)
        parent.stdout.close()
        if holder:
            os.kill(holder, signal.SIGKILL)


def parent_main(state_dir: str, restarted: bool) -> None:
    shard = start_shard(state_dir)
    client = crash_and_wait(shard) if restarted else shard._client
    holder = subprocess.Popen(["sleep", "60"], stdout=subprocess.DEVNULL,
                              pass_fds=(client._sock.fileno(),))
    time.sleep(1.0)
    print(client.pid, holder.pid, flush=True)
    time.sleep(60)


if __name__ == "__main__":
    parent_main(sys.argv[1], sys.argv[2] == "1")
