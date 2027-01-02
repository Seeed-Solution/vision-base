"""RuntimeClient: spawn/supervise one vb-runtime child process and speak the
§6.3 wire protocol over an AF_UNIX socketpair (spec BASE-1 §6.4).

Threading rules (M1.12): ``request``/``snapshot``/``infer_image`` are thread
safe (socket writes under a lock; waiting for the reply does not hold it).
The reader thread only decodes and dispatches — hooks run on the shard's hook
thread (§6.5.1). Calling ``request`` on the reader thread raises RuntimeError.
"""
from __future__ import annotations

import itertools
import logging
import os
import queue
import re
import signal
import socket
import struct
import subprocess
import threading
import time
from typing import Callable

from . import wire
from .types import Detection, Event, FrameResult, Hello, LetterboxGeom, TensorFrame

log = logging.getLogger("vision_base.runtime_client")

__all__ = ["RuntimeError_", "RuntimeGone", "RuntimeClient"]


class RuntimeError_(Exception):
    """Native side answered ok:false."""


class RuntimeGone(Exception):
    """Child process exited / connection EOF."""


_ALIGN = {0: "center", 1: "top_left"}

# Largest VBR1 body accepted. The header's u32 would otherwise let one bad
# length make the reader buffer up to 4 GiB.
MAX_FRAME_BODY = 16 * 1024 * 1024


def _major_minor(version: str) -> tuple[int, int]:
    m = re.match(r"^(\d+)\.(\d+)", version)
    if m is None:
        raise RuntimeError_(
            f"runtime_version {version!r} is not a valid semver string")
    return int(m.group(1)), int(m.group(2))


def check_runtime_version(runtime_version: str) -> None:
    """§6.14: runtime and vision_base must agree on major.minor.

    The patch level may differ (0.1.0 vs 0.1.3 is fine); a major or minor
    mismatch is a breaking combination and ``start`` must fail fast.
    """
    from . import __version__   # lazy: runtime_client is imported by __init__
    if _major_minor(runtime_version) != _major_minor(__version__):
        raise RuntimeError_(
            f"runtime_version {runtime_version} is incompatible with "
            f"vision_base {__version__} (major.minor mismatch, §6.14)")


class _Reply:
    __slots__ = ("event", "data", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.data = None
        self.error: BaseException | None = None


def _try_each(*steps: Callable[[], object]) -> None:
    """Run every step. Neither a failing one nor its logging stops the rest."""
    for step in steps:
        try:
            step()
        except Exception:
            try:
                log.exception("cleaning up after a vb-runtime failed")
            except Exception:       # a broken log handler
                pass


class _Spawn:
    """One child and its connection, created on the spawner thread. An interrupt
    only reaches the main thread, so there it could leave a descriptor behind.
    Cancelled, it leaves nothing, and creates nothing if it was not its turn."""

    def __init__(self, argv: list[str], cfg_path: str) -> None:
        self._argv, self._cfg_path = argv, cfg_path
        self._lock = threading.Lock()
        self._cancelled = False
        self._started: tuple = (None, None)     # Popen and our socket
        self.reply: queue.SimpleQueue = queue.SimpleQueue()

    def run(self) -> None:
        proc = parent = child = error = None
        if self._cancelled:
            return
        try:
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            cmd = [a.format(fd=child.fileno()) for a in self._argv]
            proc = subprocess.Popen([*cmd, "--config", self._cfg_path],
                                    pass_fds=(child.fileno(),),
                                    stdin=subprocess.DEVNULL)
        except BaseException as exc:    # raised by result()
            error = exc
        try:
            if child is not None:
                child.close()
        except BaseException as exc:    # left open, it would hide the child's EOF
            error = error or exc
        with self._lock:
            if error is None and not self._cancelled:
                self._started, proc, parent = (proc, parent), None, None
        if proc is not None:            # nobody will take them
            _try_each(proc.kill, lambda: proc.wait(2.0))
        if parent is not None:
            _try_each(parent.close)
        self.reply.put(error)

    def result(self) -> tuple:
        error = self.reply.get()
        if error is not None:
            raise error
        return self._started

    def cancel(self) -> tuple:
        """Ends result(). Returns what the requester has to clean up."""
        with self._lock:
            self._cancelled = True
        self.reply.put(RuntimeGone("runtime closed"))
        return self._started


_spawner_lock = threading.Lock()
_spawner_queue: queue.SimpleQueue | None = None


def _spawner() -> queue.SimpleQueue:
    """Queue of the one thread that starts every vb-runtime of this process.

    vb-runtime asks for SIGTERM when its parent dies (PR_SET_PDEATHSIG), and
    Linux takes the parent to be the *thread* that started it. This thread ends
    only with the process, so the child does not die with, say, a shard's
    restart thread, and still dies with the process.
    """
    global _spawner_queue
    if _spawner_queue is None:
        with _spawner_lock:
            if _spawner_queue is None:
                requests: queue.SimpleQueue = queue.SimpleQueue()
                try:
                    threading.Thread(target=_serve, args=(requests,), daemon=True,
                                     name="vb-runtime-spawner").start()
                    _spawner_queue = requests
                except BaseException:   # it may run although start() raised
                    if _spawner_queue is not requests:
                        requests.put(None)
                    raise
    return _spawner_queue


def _serve(requests: queue.SimpleQueue) -> None:
    while (spawn := requests.get()) is not None:
        try:
            spawn.run()
        except BaseException as exc:    # every vb-runtime needs this thread
            spawn.reply.put(exc)


def _forget_spawner() -> None:
    """A forked child has neither the thread nor, maybe, a free lock."""
    global _spawner_lock, _spawner_queue
    _spawner_lock, _spawner_queue = threading.Lock(), None


os.register_at_fork(after_in_child=_forget_spawner)


class RuntimeClient:
    def __init__(self, argv: list[str], runtime_cfg_path: str, *,
                 on_frame: Callable[[int, FrameResult], None],
                 on_event: Callable[[int, Event], None],
                 on_stats: Callable[[dict], None],
                 on_state: Callable[[int, str, str], None],
                 on_exit: Callable[[int], None],
                 on_tensors: Callable[[int, TensorFrame], None] | None = None):
        # argv template: occurrences of "{fd}" are replaced by the child's
        # socketpair fd; "--config <runtime_cfg_path>" is appended.
        self.argv = list(argv)
        self.runtime_cfg_path = runtime_cfg_path
        self.on_frame = on_frame
        self.on_event = on_event
        self.on_stats = on_stats
        self.on_state = on_state
        self.on_exit = on_exit
        # Dev mode (§6.12): VBT1 records are accepted only when a tensor
        # callback is registered; otherwise they close the connection.
        self.on_tensors = on_tensors
        self.last_wire_error = ""
        self.proc: subprocess.Popen | None = None
        self.hello: Hello | None = None
        self._sock: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._reader_ident: int | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, _Reply] = {}
        self._req_ids = itertools.count(1)
        # One item once start() need not wait any longer. Not an Event: a signal
        # inside its wait() can leave it locked, and the reader stuck in set().
        self._hello_ready: queue.SimpleQueue = queue.SimpleQueue()
        self._hello_error: RuntimeError_ | None = None
        self._start_once = threading.Lock()     # taken by start(), for good
        self._spawn: _Spawn | None = None
        self._closed = False
        # How long the reader lets a child that closed the connection exit by
        # itself before it is terminated; stop() may extend it.
        self._exit_grace_s = 5.0

    # ------------------------------------------------------------------ start

    def start(self, hello_timeout_s: float = 10.0) -> Hello:
        """Start the child and wait for its hello. Works once per client.

        If this raises, an interrupt of the caller included, the child, its
        reader and the connection are gone. ``on_exit`` reports every exit after
        a fitting hello, except one caused by that cleanup; it does not wait for
        start() to return. So a child that exits by itself right after its hello
        is reported even if start() is interrupted at that very moment.
        """
        if not self._start_once.acquire(blocking=False) or self._closed:
            raise RuntimeGone("runtime already started or closed")
        self._spawn = _Spawn(self.argv, self.runtime_cfg_path)
        try:
            # kill() sets _closed and then looks for _spawn and proc; here they
            # are set before _closed is read. So one side always sees the other.
            if not self._closed:
                _spawner().put(self._spawn)
                self.proc, self._sock = self._spawn.result()
            if self._closed:
                raise RuntimeGone("runtime closed")
            self._reader = threading.Thread(target=self._read_loop,
                                            name="vb-runtime-reader",
                                            daemon=True)
            self._reader.start()
            arrived = True
            try:
                self._hello_ready.get(timeout=hello_timeout_s)
            except queue.Empty:
                arrived = False
            hello = self.hello
            if hello is not None:
                return hello
            if self._hello_error is not None:
                raise self._hello_error
            if not arrived:
                raise TimeoutError(f"hello not received within {hello_timeout_s}s")
            # reader hit EOF before hello: fail fast instead of waiting out the
            # full timeout.
            raise RuntimeGone("runtime exited before hello")
        except BaseException:
            self._closed = True
            self.hello = None           # the exit caused here is not reported
            self.proc, self._sock = self._spawn.cancel()
            self.kill()
            raise

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    # --------------------------------------------------------------- requests

    def request(self, op: str, timeout_s: float, **fields) -> dict:
        """Send one control line and block for the matching reply (by req).

        The write lock and the send share one deadline (report item 19): if
        the child is alive but no longer reading its socket, ``sendall`` used
        to block forever while holding the write lock, so ``stop()`` — which
        itself goes through ``request("stop")`` — could never be honoured and
        the process was left behind.
        """
        if threading.get_ident() == self._reader_ident:
            raise RuntimeError("request from reader thread would deadlock")
        req = f"r-{next(self._req_ids)}"
        msg = {"op": op, "req": req, **fields}
        entry = _Reply()
        with self._pending_lock:
            self._pending[req] = entry
        deadline = time.monotonic() + timeout_s
        try:
            line = wire.encode_control_line(msg)
            if not self._write_lock.acquire(
                    timeout=max(0.0, deadline - time.monotonic())):
                raise TimeoutError(f"{op} timed out waiting for the write lock")
            try:
                sock = self._sock
                if sock is None:
                    raise RuntimeGone("runtime closed")
                self._send_all(sock, line, deadline, op)
            finally:
                self._write_lock.release()
        except BaseException as e:
            with self._pending_lock:
                self._pending.pop(req, None)
            if isinstance(e, TimeoutError):
                # send/lock deadline hit (item 19). Not "the runtime is
                # gone": the child may still be alive and merely not reading,
                # so the caller keeps its own timeout semantics.
                raise
            if isinstance(e, (RuntimeGone, OSError)):
                raise RuntimeGone(f"cannot send {op}: {e}") from e
            raise
        if not entry.event.wait(max(0.0, deadline - time.monotonic())):
            with self._pending_lock:
                self._pending.pop(req, None)
            raise TimeoutError(f"{op} timed out after {timeout_s}s")
        with self._pending_lock:
            self._pending.pop(req, None)
        if entry.error is not None:
            raise entry.error
        if isinstance(entry.data, tuple):        # snapshot (meta, jpeg)
            return entry.data
        if not entry.data.get("ok"):
            raise RuntimeError_(entry.data.get("error") or f"{op} failed")
        return entry.data

    def snapshot(self, stream_index: int, seq: int = 0, track_id: int = 0,
                 crop: bool = True, max_side: int = 640,
                 timeout_s: float = 3.0) -> tuple[dict, bytes]:
        res = self.request("snapshot", timeout_s, stream_index=stream_index,
                           seq=seq, track_id=track_id, crop=crop,
                           max_side=max_side)
        return res  # type: ignore[return-value]

    def infer_image(self, jpeg: bytes, timeout_s: float = 2.0) -> dict:
        import base64
        reply = self.request("infer_image", timeout_s,
                             jpeg_b64=base64.b64encode(jpeg).decode("ascii"))
        return reply.get("applied", {})

    def stop(self, timeout_s: float = 5.0) -> None:
        """Clean stop; SIGTERM after timeout, SIGKILL 2 s later (§6.4)."""
        if self.proc is None:           # no child yet that could be asked
            self.kill()
            return
        self._exit_grace_s = max(self._exit_grace_s, timeout_s)
        try:
            self.request("stop", timeout_s)
        except (TimeoutError, RuntimeError_, RuntimeGone, RuntimeError, OSError):
            pass
        # Only now is the socket off limits: the stop control line above must
        # still be able to leave (a writer that is already stuck is released
        # by the shutdown in _close_socket).
        self._closed = True
        if self.proc is not None:
            try:
                self.proc.wait(timeout_s)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(2.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(2.0)
        self._close_socket()
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout_s)

    def kill(self) -> None:
        self._closed = True
        if self._spawn is not None:
            self._spawn.cancel()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(2.0)
            except subprocess.TimeoutExpired:
                pass
        self._close_socket()
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(2.0)

    def _send_all(self, sock: socket.socket, data: bytes, deadline: float,
                  op: str) -> None:
        """Write *data* without ever blocking past *deadline* (report item 19).

        ``socket.sendall`` has no timeout of its own: when the child stops
        reading, it waits forever with the write lock held, and ``stop()`` —
        which sends a control line of its own — can then never be honoured.

        ``select`` alone does not fix it on a stream socket: it reports
        "writable" for any room at all, and the blocking ``send`` of a large
        buffer then waits for the whole thing. ``SO_SNDTIMEO`` bounds each
        individual send — send direction only, so the reader thread's
        blocking ``recv`` is untouched — and the deadline is re-checked
        between chunks.
        """
        self._set_send_timeout(sock, max(0.01, min(0.5, deadline - time.monotonic())))
        view = memoryview(data)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{op} send timed out")
            if self._closed:
                raise RuntimeGone(f"cannot send {op}: runtime closed")
            try:
                sent = sock.send(view)
            except BlockingIOError:
                continue        # kernel send buffer full; retry until deadline
            if sent == 0:
                raise RuntimeGone(f"cannot send {op}: socket closed by peer")
            view = view[sent:]

    @staticmethod
    def _set_send_timeout(sock: socket.socket, seconds: float) -> None:
        tv = struct.pack("@ll", int(seconds), int((seconds % 1) * 1e6))
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, tv)
        except (OSError, AttributeError):
            pass

    def _close_socket(self) -> None:
        """Shutdown then close: unblocks any writer stuck in ``_send_all``."""
        sock = self._sock
        self._sock = None
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    # ------------------------------------------------------------------ reader

    def _read_loop(self) -> None:
        self._reader_ident = threading.get_ident()
        sock = self._sock
        buf = b""
        desynced = False
        while sock is not None and not desynced:    # None: kill() was faster
            try:
                chunk = sock.recv(65536)
            except OSError:
                chunk = b""
            if not chunk:
                break
            buf += chunk
            while True:
                if len(buf) < wire.HEADER.size:
                    break
                try:
                    magic, n = wire.decode_header(buf[:8])
                except wire.WireError:
                    buf = b""
                    break
                if magic == wire.MAGIC_FRAME and n > MAX_FRAME_BODY:
                    # Record boundaries can no longer be trusted: stop parsing
                    # and take the EOF path below (waiters, on_exit, restart).
                    self.last_wire_error = (
                        f"VBR1 body of {n} bytes exceeds {MAX_FRAME_BODY}")
                    self._close_socket()
                    desynced = True
                    break
                if len(buf) < 8 + n:
                    break
                body = buf[8:8 + n]
                buf = buf[8 + n:]
                try:
                    self._dispatch(magic, body)
                except Exception:
                    pass  # decode errors: drop record, keep the connection
        # The connection is over: fail all pending waiters, report exit code.
        # A missing socket means this side hung up (oversize or unexpected
        # record), so the child gets little time to notice. Closing before the
        # waiters are collected leaves no request behind that nobody answers.
        grace_s = 1.0 if self._sock is None else self._exit_grace_s
        self._close_socket()
        self._hello_ready.put(None)  # unblock start() if hello never arrived
        with self._pending_lock:
            entries = list(self._pending.values())
            self._pending.clear()
        for e in entries:
            e.error = RuntimeGone("runtime closed connection")
            e.event.set()
        code = self._reap(grace_s)
        # Only exits after a fitting hello go to on_exit; earlier failures
        # surface as start() raising.
        if self.hello is None:
            return
        try:
            self.on_exit(code)
        except Exception:
            pass

    def _reap(self, grace_s: float) -> int:
        """Collect the child in bounded time, by force if it does not exit.

        Runs on the reader thread, so it must not call ``stop``/``kill``, which
        join that thread. Popen allows both to signal and wait concurrently.
        """
        if self.proc is None:
            return -1
        for wait_s, escalate in ((grace_s, self.proc.terminate),
                                 (2.0, self.proc.kill)):
            try:
                return self.proc.wait(wait_s)
            except subprocess.TimeoutExpired:
                escalate()
        try:
            return self.proc.wait(2.0)
        except subprocess.TimeoutExpired:       # stuck in the kernel
            return -signal.SIGKILL

    def _dispatch(self, magic: bytes, body: bytes) -> None:
        if magic == wire.MAGIC_FRAME:
            self.on_frame(*self._decode_frame(body))
        elif magic == wire.MAGIC_EVENT:
            obj = wire.decode_event(body)
            ev = Event(stream_id="", seq=obj.get("seq", 0),
                       wall_ms=obj.get("wall_ms", 0.0),
                       analyzer=obj.get("analyzer", ""),
                       type=obj.get("type", ""),
                       track_id=obj.get("track_id", 0),
                       fields=obj.get("fields", {}))
            self.on_event(obj.get("stream_index", 0), ev)
        elif magic == wire.MAGIC_CONTROL:
            self._dispatch_control(wire.decode_event(body))
        elif magic == wire.MAGIC_SNAPSHOT:
            meta, jpeg = wire.decode_snapshot(body)
            req = meta.get("req")
            if req:
                with self._pending_lock:
                    entry = self._pending.pop(req, None)
                if entry is not None:
                    entry.data = (meta, jpeg)
                    entry.event.set()
        elif magic == wire.MAGIC_TENSOR:
            self._dispatch_tensor(body)

    def _dispatch_tensor(self, body: bytes) -> None:
        """§6.12: VBT1 outside dev mode = unknown magic -> error + close."""
        if self.on_tensors is None:
            self.last_wire_error = "unexpected VBT1 record outside dev mode"
            try:
                if len(body) < 4:
                    raise wire.WireError("truncated VBT1 body")
                stream_index = struct.unpack_from("<I", body, 0)[0]
            except wire.WireError:
                stream_index = 0
            try:
                self.on_state(stream_index, "error", self.last_wire_error)
            except Exception:
                pass
            sock = self._sock
            self._sock = None
            if sock is not None:
                try:
                    sock.close()      # reader loop exits via EOF/OSError
                except OSError:
                    pass
            return
        tf = wire.decode_tensors(body)
        self.on_tensors(tf.stream_index, tf)   # type: ignore[attr-defined]

    def _dispatch_control(self, obj: dict) -> None:
        op = obj.get("op")
        if op == "hello":
            if self.hello is not None or self._hello_error is not None:
                return                  # the first one counts
            hello = Hello(
                runtime_version=obj.get("runtime_version", ""),
                abi=int(obj.get("abi", 0)),
                backend=obj.get("backend", ""),
                caps=dict(obj.get("caps", {})),
                model_hw=tuple(obj.get("model_hw", (0, 0))),
                model_sha256=obj.get("model_sha256", ""),
                attr_names=tuple(obj.get("attr_names", ())),
                pid=int(obj.get("pid", 0)),
                stage2_ready=bool(obj.get("stage2_ready", False)))
            try:
                check_runtime_version(hello.runtime_version)
                self.hello = hello
            except RuntimeError_ as exc:
                self._hello_error = exc
            if self._closed:            # too late; start() gave up on it
                self.hello = None
            self._hello_ready.put(None)
        elif op == "reply":
            req = obj.get("req")
            with self._pending_lock:
                # Taken out here, not by the requester: a disconnect right after
                # this reply must not overwrite an answer already given.
                entry = self._pending.pop(req, None)
            if entry is not None:
                entry.data = obj
                entry.event.set()
        elif op == "stats":
            self.on_stats(obj)
        elif op == "stream_state":
            self.on_state(int(obj.get("stream_index", 0)),
                          obj.get("state", ""), obj.get("error", "") or "")

    def _decode_frame(self, body: bytes) -> tuple[int, FrameResult]:
        attr_names = self.hello.attr_names if self.hello else ()
        d = wire.decode_result(body, attr_names)
        geom = LetterboxGeom(
            src_w=d["src_w"], src_h=d["src_h"], model_w=d["model_w"],
            model_h=d["model_h"], scale=d["scale"], pad_x=d["pad_x"],
            pad_y=d["pad_y"], align=_ALIGN.get(d["align"], "center"))
        detections = [Detection(
            cx=x["cx"], cy=x["cy"], w=x["w"], h=x["h"], score=x["score"],
            class_id=x["class_id"], track_id=x["track_id"],
            keypoints=tuple(v for kpt in x["keypoints"] for v in kpt),
            attrs=tuple(x["attrs"]),
            embedding=x["embedding"]) for x in d["detections"]]
        res = FrameResult(stream_id="", seq=d["seq"], wall_ms=d["wall_ms"],
                          geom=geom, detections=detections,
                          inference_ms=d["inference_ms"],
                          queue_delay_ms=d["queue_delay_ms"],
                          monotonic_ms=d["monotonic_ms"])
        return d["stream_index"], res
