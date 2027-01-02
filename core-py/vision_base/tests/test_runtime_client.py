"""Tests for vision_base.runtime_client (spec BASE-1 §8 M1.12) against the
Python fake native process (tests/fake_runtime.py)."""
from __future__ import annotations

import gc
import json
import os
import pathlib
import queue
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

import pytest

from late_reply import consume_replies_after
from vision_base import __version__, runtime_client, wire
from vision_base.runtime_client import (MAX_FRAME_BODY, RuntimeGone,
                                        RuntimeError_, RuntimeClient)
from vision_base.types import StreamSpec

FAKE = os.path.join(os.path.dirname(__file__), "fake_runtime.py")


def make_argv() -> list[str]:
    return [sys.executable, FAKE, "--ipc-fd", "{fd}"]


def noop(*a):
    pass


def make_client(**cb) -> RuntimeClient:
    cbs = {"on_frame": noop, "on_event": noop, "on_stats": noop,
           "on_state": noop, "on_exit": noop}
    cbs.update(cb)
    return RuntimeClient(make_argv(), "unused.json", **cbs)


def add_stream(client: RuntimeClient, index: int = 0) -> dict:
    spec = StreamSpec(stream_id=f"cam-{index}", url="fake://")
    return client.request("add", 5.0, stream={
        "index": index, "id": spec.stream_id, "url": spec.url, "name": "",
        "transport": spec.transport, "score_threshold": 0.35,
        "options": spec.options}, analyzers=[])


def test_hello_and_pid(tmp_path, monkeypatch):
    client = make_client()
    hello = client.start(5.0)
    assert hello.runtime_version == f"{__version__}-fake"
    assert hello.abi == 1
    assert hello.backend == "fake"
    assert hello.model_hw == (320, 320)
    assert hello.pid == client.pid
    assert client.pid == client.proc.pid
    client.stop()
    assert client.proc.wait(timeout=5) == 0


def test_hello_timeout_raises(monkeypatch):
    monkeypatch.setenv("FAKE_NO_HELLO", "1")
    client = make_client()
    with pytest.raises(TimeoutError):
        client.start(1.0)
    assert client.proc.poll() is not None  # child killed


def test_exit_before_hello_raises_runtime_gone(monkeypatch):
    monkeypatch.setenv("FAKE_EXIT_BEFORE_HELLO", "1")
    exits: list[int] = []
    client = make_client(on_exit=exits.append)
    with pytest.raises(RuntimeGone):
        client.start(5.0)
    assert exits == []  # pre-hello exits surface only via start() raising (review 2026-09-26)


def test_request_reply_pairing_by_req():
    client = make_client()
    client.start(5.0)
    results: dict[int, dict] = {}

    def do(i: int) -> None:
        results[i] = client.request("set_threshold", 5.0, stream_index=0,
                                    value=0.1 * (i + 1))

    threads = [threading.Thread(target=do, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert len(results) == 5
    for i, reply in results.items():
        assert reply["ok"] is True
        assert reply["applied"]["value"] == pytest.approx(0.1 * (i + 1))
    client.stop()


def test_ok_false_raises_runtime_error():
    client = make_client()
    client.start(5.0)
    with pytest.raises(RuntimeError_):
        client.request("bogus_op", 5.0)
    client.stop()


def test_crash_pending_request_gone_and_on_exit(monkeypatch):
    monkeypatch.setenv("FAKE_CRASH_AFTER", "1")
    exits: list[int] = []
    client = make_client(on_exit=exits.append)
    client.start(5.0)
    assert add_stream(client)["ok"] is True      # line 1 -> ok
    with pytest.raises(RuntimeGone):             # line 2 -> crash, no reply
        client.request("set_threshold", 5.0, stream_index=0, value=0.5)
    deadline = time.time() + 5
    while not exits and time.time() < deadline:
        time.sleep(0.05)
    assert exits and exits[0] != 0


def test_snapshot_returns_meta_and_jpeg():
    client = make_client()
    client.start(5.0)
    add_stream(client)
    meta, jpeg = client.snapshot(0, max_side=192, timeout_s=3.0)
    assert meta["stream_index"] == 0
    assert meta["mime"] == "image/jpeg"
    assert jpeg.startswith(b"\xff\xd8")
    client.stop()


def test_infer_image():
    client = make_client()
    client.start(5.0)
    applied = client.infer_image(b"\xff\xd8xx", timeout_s=3.0)
    assert applied["text"] == "AB"
    client.stop()


def test_request_on_reader_thread_raises():
    errors: list[BaseException] = []

    def on_stats(stats: dict) -> None:
        try:
            client.request("set_threshold", 1.0, stream_index=0, value=0.5)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    client = make_client(on_stats=on_stats)
    import os
    os.environ["FAKE_STATS"] = "1"
    try:
        client.start(5.0)
        deadline = time.time() + 5
        while not errors and time.time() < deadline:
            time.sleep(0.05)
    finally:
        os.environ.pop("FAKE_STATS", None)
        client.stop()
    assert errors and isinstance(errors[0], RuntimeError)
    assert "deadlock" in str(errors[0])


def test_on_frame_and_on_event_delivery():
    frames: list[tuple[int, object]] = []
    events: list[tuple[int, object]] = []
    client = make_client(on_frame=lambda i, r: frames.append((i, r)),
                         on_event=lambda i, e: events.append((i, e)))
    client.start(5.0)
    add_stream(client, index=3)
    deadline = time.time() + 5
    while (not frames or not events) and time.time() < deadline:
        time.sleep(0.05)
    assert frames
    idx, res = frames[0]
    assert idx == 3
    assert res.seq >= 1
    assert res.geom.src_w == 1280 and res.geom.model_w == 320
    assert len(res.detections) == 1
    d = res.detections[0]
    assert d.track_id >= 1 and 0.0 <= d.score <= 1.0
    idx, ev = events[0]
    assert idx == 3 and ev.type == "tick" and ev.analyzer == "tick"
    client.stop()


def test_stop_reclaims_child_that_stopped_reading(monkeypatch):
    """Review item 19: a child that is alive but no longer drains its socket
    must not be able to keep ``stop()`` from reclaiming it.

    Without a send deadline the first ``sendall`` after the socket buffer
    fills blocks forever while holding the write lock, and ``stop()`` — which
    itself sends a control line — never returns.
    """
    monkeypatch.setenv("FAKE_DEAF", "1")
    client = make_client()
    try:
        client.start(5.0)
        # fill the socket buffer: 4 MiB cannot fit, and the child reads none
        # of it, so the write deadline is what ends the call.
        big = "x" * (4 * 1024 * 1024)
        with pytest.raises(TimeoutError):
            client.request("add", 1.0, stream={"index": 0, "id": "cam-0",
                                               "url": big})
        assert client.proc.poll() is None        # the child is still alive

        done = []
        t = threading.Thread(target=lambda: (client.stop(timeout_s=1.0),
                                             done.append(True)))
        t.daemon = True
        t.start()
        t.join(timeout=20.0)
        assert done, "stop() did not return: a blocked send still owns the lock"
        assert client.proc.poll() is not None    # child reclaimed
    finally:
        client.kill()


def test_frame_body_limit_is_inclusive_and_only_for_vbr1():
    """16 MiB decodes, one byte more disconnects before any body is awaited;
    VBS1 and VBT1 above the limit still pass."""
    frames, records = [], []
    client = make_client(on_frame=lambda idx, res: frames.append(res))
    dispatch = client._dispatch

    def record(magic, body):
        records.append((magic, len(body)))
        if magic == wire.MAGIC_FRAME:
            dispatch(magic, body)

    client._dispatch = record
    client._sock, peer = socket.socketpair()
    reader = threading.Thread(target=client._read_loop, daemon=True)
    reader.start()
    # 36792 detections with 107 attributes each fill the limit exactly.
    fixed = struct.pack("<IQd4i3fBBHffBBH", 0, 1, 0.0, 640, 640, 640, 640,
                        1.0, 0.0, 0.0, 0, 0, 36792, 0.0, 0.0, 107, 0, 0)
    over = MAX_FRAME_BODY + 1
    with peer:
        peer.sendall(wire.HEADER.pack(wire.MAGIC_FRAME, MAX_FRAME_BODY)
                     + fixed.ljust(MAX_FRAME_BODY, b"\0"))
        for magic in (wire.MAGIC_SNAPSHOT, wire.MAGIC_TENSOR):
            peer.sendall(wire.HEADER.pack(magic, over) + bytes(over))
        assert reader.is_alive() and client.last_wire_error == ""
        peer.sendall(wire.HEADER.pack(wire.MAGIC_FRAME, over))
        reader.join(20)
        assert not reader.is_alive()
        assert peer.recv(1) == b""              # our end is closed
    assert MAX_FRAME_BODY == 16 * 1024 * 1024
    assert [len(f.detections) for f in frames] == [36792]
    assert records == [(wire.MAGIC_FRAME, MAX_FRAME_BODY),
                       (wire.MAGIC_SNAPSHOT, over), (wire.MAGIC_TENSOR, over)]
    assert str(over) in client.last_wire_error


def assert_reaped(client, exits, code):
    """Reader finished, one exit report, no process or zombie left."""
    client._reader.join(15)
    assert not client._reader.is_alive()
    assert exits == [code] and client.proc.returncode == code
    with pytest.raises(ProcessLookupError):
        os.kill(client.pid, 0)
    assert client._pending == {}


@pytest.mark.parametrize("stuck, code", [("1", -signal.SIGTERM),
                                         ("kill", -signal.SIGKILL)])
@pytest.mark.parametrize("stop_meanwhile", [False, True])
def test_oversize_frame_reaps_a_child_that_will_not_exit(
        stuck, code, stop_meanwhile, monkeypatch):
    monkeypatch.setenv("FAKE_OVERSIZE", "3")
    monkeypatch.setenv("FAKE_STUCK", stuck)
    exits, errors = [], []
    client = make_client(on_exit=exits.append)
    client.start(5.0)

    def ask():
        try:
            client.snapshot(0, timeout_s=30.0)
        except Exception as exc:
            errors.append(exc)

    try:
        askers = [threading.Thread(target=ask) for _ in range(3)]
        for t in askers:
            t.start()
        for t in askers:
            t.join(10)
        assert [type(e) for e in errors] == [RuntimeGone] * 3
        if stop_meanwhile:
            client.stop(timeout_s=5.0)
        assert_reaped(client, exits, code)
        client.stop(timeout_s=1.0)              # nothing left to do
        assert exits == [code]
    finally:
        client.kill()


@pytest.mark.parametrize("cause", ["vbt1", "hangup"])
def test_other_disconnects_reap_a_child_that_will_not_exit(cause, monkeypatch):
    """An unexpected VBT1 record, and a child that hangs up but stays alive."""
    monkeypatch.setenv("FAKE_STUCK", "1")
    if cause == "vbt1":
        monkeypatch.setenv("FAKE_DEV_TENSORS", "1")
    exits = []
    client = make_client(on_exit=exits.append)
    client._exit_grace_s = 0.5
    client.start(5.0)
    try:
        add_stream(client)
        if cause == "hangup":
            with pytest.raises(RuntimeGone):
                client.request("configure_analyzer", 10.0, stream_index=0,
                               name="zone", config={"fake": "hangup"})
        assert_reaped(client, exits, -signal.SIGTERM)
    finally:
        client.kill()


def test_replies_survive_a_disconnect_in_the_same_batch(monkeypatch):
    """Both replies and the oversize header arrive in one read, and no
    requester runs until the reader has finished."""
    client = make_client()
    client._sock, peer = socket.socketpair()
    reader = threading.Thread(target=client._read_loop, daemon=True)

    consume_replies_after(reader, monkeypatch)
    results = {}

    def ask(op):
        try:
            results[op] = client.request(op, 10.0)["applied"]
        except Exception as exc:
            results[op] = exc

    askers = [threading.Thread(target=ask, args=(op,), daemon=True)
              for op in ("accepted", "refused", "unanswered")]
    for t in askers:
        t.start()
    with peer, peer.makefile("rb") as lines:
        reqs = {m["op"]: m["req"]
                for m in (json.loads(lines.readline()) for _ in askers)}

        def reply(op, **fields):
            body = json.dumps(
                {"op": "reply", "req": reqs[op], **fields}).encode()
            return wire.HEADER.pack(wire.MAGIC_CONTROL, len(body)) + body

        peer.sendall(reply("accepted", ok=True, applied={"n": 1})
                     + reply("refused", ok=False, error="bad config")
                     + wire.HEADER.pack(wire.MAGIC_FRAME, MAX_FRAME_BODY + 1))
        reader.start()
        for t in askers:
            t.join(10)
    assert results["accepted"] == {"n": 1}
    assert type(results["refused"]) is RuntimeError_
    assert str(results["refused"]) == "bad config"
    assert type(results["unanswered"]) is RuntimeGone


# ------------------------------------------------------- starting the child


def open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def assert_nothing_left(client, fds):
    """No child, reader or descriptor, and no second child from this client."""
    deadline = time.monotonic() + 10        # the spawner may still clean up
    while open_fds() != fds and time.monotonic() < deadline:
        time.sleep(0.02)
    assert open_fds() == fds
    assert client.proc is None or client.proc.returncode is not None
    assert client._reader is None or not client._reader.is_alive()
    with pytest.raises(RuntimeGone, match="already started"):
        client.start(5.0)
    assert open_fds() == fds


def interrupt_when(event: threading.Event) -> None:
    """A real SIGINT for the main thread, a moment after ``event``."""
    def run():
        assert event.wait(10)
        time.sleep(0.1)
        os.kill(os.getpid(), signal.SIGINT)
    threading.Thread(target=run, daemon=True).start()


class HeldPopen:
    """The child exists, but Popen has not returned yet."""

    def __init__(self, monkeypatch):
        self.created, self.release = threading.Event(), threading.Event()
        self.children = []
        self._popen = subprocess.Popen
        monkeypatch.setattr(subprocess, "Popen", self)

    def __call__(self, *args, **kwargs):
        self.children.append(self._popen(*args, **kwargs))
        self.created.set()
        assert self.release.wait(20)
        return self.children[-1]

    def assert_one_collected(self):
        """By the client or the spawner; reading returncode collects nothing."""
        deadline = time.monotonic() + 10
        while (self.children[0].returncode is None
               and time.monotonic() < deadline):
            time.sleep(0.02)
        assert [c.returncode is not None for c in self.children] == [True]


def test_interrupt_while_the_child_is_being_created(monkeypatch):
    exits = []
    client = make_client(on_exit=exits.append)
    fds = open_fds()
    popen = HeldPopen(monkeypatch)
    interrupt_when(popen.created)
    with pytest.raises(KeyboardInterrupt):
        client.start(30.0)
    with pytest.raises(RuntimeGone):
        client.start(5.0)                   # while Popen is still under way
    popen.release.set()
    assert_nothing_left(client, fds)
    popen.assert_one_collected()
    assert exits == []


@pytest.mark.parametrize("close", ["kill", "stop"])
def test_closing_a_queued_start_creates_no_child(close, monkeypatch):
    """Another client's Popen hangs. The one behind it in the queue ends at once
    when closed, and its child is never created."""
    first, second = make_client(), make_client()
    fds = open_fds()
    popen = HeldPopen(monkeypatch)
    errors = []

    def start(client):
        try:
            client.start(10.0)
        except Exception as exc:
            errors.append((client, type(exc)))

    threads = [threading.Thread(target=start, args=(c,), daemon=True)
               for c in (first, second)]
    threads[0].start()
    assert popen.created.wait(10)
    threads[1].start()
    time.sleep(0.3)
    assert threads[1].is_alive()
    second.kill() if close == "kill" else second.stop()
    threads[1].join(3)
    assert not threads[1].is_alive() and errors == [(second, RuntimeGone)]
    popen.release.set()
    threads[0].join(10)
    assert first.hello is not None and len(errors) == 1
    first.stop()
    assert_nothing_left(second, fds)
    assert second.proc is None and len(popen.children) == 1


def test_interrupt_before_the_request_is_queued(monkeypatch):
    """The descriptor is closed by start(), not by whoever drops the exception."""
    class Interrupted:
        def put(self, spawn):
            raise KeyboardInterrupt

    client = make_client()
    fds = open_fds()
    with monkeypatch.context() as m:
        m.setattr(runtime_client, "_spawner", Interrupted)
        with pytest.raises(KeyboardInterrupt) as kept:
            client.start(5.0)
    gc.collect()
    assert open_fds() == fds and kept.value.__traceback__ is not None
    assert_nothing_left(client, fds)


def spawner_threads() -> set:
    return {t for t in threading.enumerate() if t.name == "vb-runtime-spawner"}


def test_interrupt_while_the_spawner_is_being_created(monkeypatch):
    """The thread exists, but Thread.start() was left by a real SIGINT."""
    before = spawner_threads()
    monkeypatch.setattr(runtime_client, "_spawner_queue", None)
    created, real = threading.Event(), threading.Thread._bootstrap_inner

    def delayed(thread):
        if thread.name == "vb-runtime-spawner" and not created.is_set():
            created.set()
            time.sleep(1.0)
        real(thread)

    monkeypatch.setattr(threading.Thread, "_bootstrap_inner", delayed)
    client = make_client()
    fds = open_fds()
    interrupt_when(created)
    with pytest.raises(KeyboardInterrupt):
        client.start(5.0)
    assert_nothing_left(client, fds)
    time.sleep(1.5)                                 # it is running by now
    other = make_client()
    other.start(5.0)
    other.stop()
    mine = spawner_threads() - before
    runtime_client._spawner_queue.put(None)         # this test's own one
    for t in mine:
        t.join(5 if len(mine) == 1 else 0.1)
    assert len(mine) == 1


@pytest.mark.parametrize("close", ["kill", "stop"])
def test_closing_while_the_child_is_being_created(close, monkeypatch):
    """shard.stop() may close a client whose start() is still in flight."""
    exits, errors = [], []
    client = make_client(on_exit=exits.append)
    fds = open_fds()
    popen = HeldPopen(monkeypatch)

    def start():
        try:
            client.start(10.0)
        except Exception as exc:
            errors.append(type(exc))

    t = threading.Thread(target=start, daemon=True)
    t.start()
    assert popen.created.wait(10)
    client.kill() if close == "kill" else client.stop(0.2)
    popen.release.set()
    t.join(10)
    assert not t.is_alive() and errors == [RuntimeGone]
    assert_nothing_left(client, fds)
    popen.assert_one_collected()
    assert exits == []


def test_closing_before_start():
    client = make_client()
    fds = open_fds()
    client.kill()
    assert_nothing_left(client, fds)
    assert client.proc is None


def test_a_missing_binary_raises_in_the_caller():
    client = make_client()
    client.argv[0] = "/nonexistent/vb-runtime"
    fds = open_fds()
    with pytest.raises(FileNotFoundError):
        client.start(5.0)
    assert client.proc is None
    assert_nothing_left(client, fds)


@pytest.mark.parametrize("name", ["vb-runtime-spawner", "vb-runtime-reader"])
def test_a_thread_that_cannot_start_leaves_nothing(name, monkeypatch):
    real_start = threading.Thread.start

    def start(thread):
        if thread.name == name:
            raise RuntimeError("can't start new thread")
        real_start(thread)

    client = make_client()
    fds = open_fds()
    with monkeypatch.context() as m:
        if name == "vb-runtime-spawner":
            m.setattr(runtime_client, "_spawner_queue", None)
        m.setattr(threading.Thread, "start", start)
        with pytest.raises(RuntimeError, match="new thread"):
            client.start(5.0)
    assert_nothing_left(client, fds)


def test_a_failing_close_collects_the_child(monkeypatch):
    client = make_client()
    fds = open_fds()
    popen = HeldPopen(monkeypatch)
    popen.release.set()
    real_close, failed = socket.socket.close, []

    def close(sock):
        real_close(sock)
        if threading.current_thread().name == "vb-runtime-spawner" and not failed:
            failed.append(True)
            raise OSError("close failed")

    monkeypatch.setattr(socket.socket, "close", close)
    with pytest.raises(OSError, match="close failed"):
        client.start(5.0)
    assert_nothing_left(client, fds)
    popen.assert_one_collected()


@pytest.mark.parametrize("env, timeout_s, error", [
    ("FAKE_NO_HELLO", 0.5, TimeoutError),
    ("FAKE_EXIT_BEFORE_HELLO", 10.0, RuntimeGone),
    ("FAKE_VERSION", 10.0, RuntimeError_)])
def test_a_start_without_a_fitting_hello_leaves_nothing(
        env, timeout_s, error, monkeypatch):
    monkeypatch.setenv(env, "9.9.9")
    exits = []
    client = make_client(on_exit=exits.append)
    fds = open_fds()
    with pytest.raises(error):
        client.start(timeout_s)
    assert_nothing_left(client, fds)
    assert exits == [] and client.hello is None


@pytest.mark.parametrize("hello", ["missing", "arrived"])
def test_interrupt_while_waiting_for_hello(hello, monkeypatch):
    waiting = threading.Event()

    class Waiting(queue.SimpleQueue):
        def get(self, timeout=None):
            if hello == "arrived":
                super().get(timeout=timeout)
            waiting.set()
            return queue.SimpleQueue().get(timeout=timeout)

    if hello == "missing":
        monkeypatch.setenv("FAKE_NO_HELLO", "1")
    exits = []
    client = make_client(on_exit=exits.append)
    client._hello_ready = Waiting()
    fds = open_fds()
    interrupt_when(waiting)
    with pytest.raises(KeyboardInterrupt):
        client.start(30.0)
    assert_nothing_left(client, fds)
    assert exits == [] and client.hello is None


@pytest.mark.parametrize("versions, stays, accepted", [
    (["9.9.9", __version__], True, False),
    ([__version__, "9.9.9"], True, True),
    ([__version__, __version__], False, True)])
def test_only_the_first_hello_counts(versions, stays, accepted, tmp_path):
    """All of them arrive in one write, and start() looks only afterwards."""
    script = tmp_path / "hellos.py"
    script.write_text(f"""
import json, os, struct, sys, time
def hello(pid, version):
    body = json.dumps({{"op": "hello", "pid": pid,
                       "runtime_version": version}}).encode()
    return struct.pack("<4sI", b"VBC1", len(body)) + body
os.write(int(sys.argv[1]), b"".join(
    hello(i, v) for i, v in enumerate({versions!r}, 1)))
time.sleep(60 * {stays:d})
""")

    class Late(queue.SimpleQueue):
        def get(self, timeout=None):
            super().get(timeout=timeout)
            time.sleep(0.3)

    exits = []
    client = make_client(on_exit=exits.append)
    client.argv = [sys.executable, str(script), "{fd}"]
    client._hello_ready = Late()
    fds = open_fds()
    if accepted:
        assert client.start(10.0).pid == 1
        if stays:
            client.kill()
        client._reader.join(10)
        assert exits == [-signal.SIGKILL if stays else 0]
    else:
        with pytest.raises(RuntimeError_, match="9.9.9"):
            client.start(10.0)
        assert exits == [] and client.hello is None
    assert_nothing_left(client, fds)


def test_exit_right_after_hello_is_reported_once(monkeypatch):
    monkeypatch.setenv("FAKE_EXIT_AFTER_HELLO", "1")
    for _ in range(5):
        exits = []
        client = make_client(on_exit=exits.append)
        fds = open_fds()
        assert client.start(5.0).backend == "fake"
        client._reader.join(10)
        assert_nothing_left(client, fds)
        assert exits == [3]


def test_children_survive_their_caller_on_one_spawner_thread():
    clients = [make_client() for _ in range(3)]
    for client in clients:
        t = threading.Thread(target=client.start)
        t.start()
        t.join(15)
        assert not t.is_alive() and client.hello is not None
    names = [t.name for t in threading.enumerate()]
    assert names.count("vb-runtime-spawner") == 1
    for client in clients:
        client.stop()


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_process_gets_its_own_spawner():
    """The child has no spawner thread, and the lock may be held by a thread
    that does not exist there either."""
    client = make_client()
    client.start(5.0)
    with runtime_client._spawner_lock:
        pid = os.fork()
        if pid == 0:
            try:
                mine = make_client()
                ok = mine.start(10.0).pid == mine.pid
                mine.stop()
                os._exit(0 if ok else 1)
            finally:
                os._exit(2)
    deadline = time.monotonic() + 20
    while (done := os.waitpid(pid, os.WNOHANG)) == (0, 0):
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
        time.sleep(0.05)
    assert os.waitstatus_to_exitcode(done[1]) == 0
    assert client.proc.poll() is None                   # ours is not affected
    client.stop()


def test_extension_reaches_the_public_types_and_bad_frames_are_skipped():
    """A malformed tail drops that frame only. The capture clock is independent
    of wall_ms, and a vector never shows up in repr()."""
    fixture = (pathlib.Path(__file__).resolve().parents[3]
               / "contracts/fixtures/vb/wire_case4.bin").read_bytes()
    body = fixture[8:-52]                                   # without its tail
    plain = bytearray(wire.HEADER.pack(wire.MAGIC_FRAME, len(body)) + body)
    plain[69] = 0
    tail = len(fixture) - 52
    frames = []
    client = make_client(on_frame=lambda idx, res: frames.append(res))
    client._sock, peer = socket.socketpair()
    with peer:
        for wall_ms, mono_ms in ((9000.0, 1000.0), (4000.0, 1040.0),
                                 (9000.0, -1.0), (14000.0, 1080.0)):
            record = bytearray(fixture)
            struct.pack_into("<d", record, 20, wall_ms)
            struct.pack_into("<d", record, tail, mono_ms)
            peer.sendall(record)
        peer.sendall(plain)
    client._read_loop()
    assert [f.monotonic_ms for f in frames] == [1000.0, 1040.0, 1080.0, None]
    assert [f.wall_ms for f in frames[:3]] == [9000.0, 4000.0, 14000.0]
    assert [struct.unpack("<4f", d.embedding) if d.embedding else None
            for d in frames[0].detections] == \
        [(1.0, 0.0, 0.0, 0.0), None, (0.5, -0.5, 0.5, -0.5)]
    assert all(d.embedding == b"" for d in frames[3].detections)
    assert "embedding" not in repr(frames[0])
    assert repr(frames[0].detections[0].embedding) not in repr(frames[0])
