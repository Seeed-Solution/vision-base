"""Embedding streams end to end: real vb-runtime, real ONNX, public types.

Run with VB_STAGE2_RUNTIME_BIN. The model averages each channel of its crop, so
every vector can be recomputed from the synthetic pixels and the box it came with.
"""
from __future__ import annotations

import json
import math
import os
import signal
import struct
import threading
import time

import pytest

from vision_base.apps import ConfigApp
from vision_base.geom import box_to_source_norm
from vision_base.hooks import ConfigureError
from vision_base.shard import Shard
from vision_base.types import StreamSpec

W, H, IN_W = 256, 192, 8        # 256 * 3 bytes per row: all rows are identical


class Recorder(ConfigApp):
    wants_frames = True
    frame_stride = 1

    def __init__(self):
        super().__init__()
        self.frames, self.states, self.delay_ms = [], [], []

    def on_frame(self, ctx, res):
        self.delay_ms.append(time.monotonic() * 1000 - res.monotonic_ms)
        self.frames.append(res)
        return super().on_frame(ctx, res)

    def on_stream_state(self, ctx, state, error):
        self.states.append(state)
        return []


class Publisher:
    def __init__(self):
        self.lock, self.payloads = threading.Lock(), []

    def submit(self, topic, payload, qos=0, retain=False):
        with self.lock:
            self.payloads.append(payload)


def expected_vector(frame, det) -> list[float]:
    cx, _, w, _ = box_to_source_norm(frame.geom, det.cx, det.cy, det.w, det.h)
    x0, x1 = max(0.0, cx - w / 2) * W, min(1.0, cx + w / 2) * W
    means = []
    for channel in (2, 1, 0):                       # color: bgr
        total = 0.0
        for i in range(IN_W):
            x = min(max(x0 + (i + 0.5) * (x1 - x0) / IN_W - 0.5, 0.0), W - 1.0)
            left = int(x)
            a, b = ((frame.seq * 31 + 3 * p + channel) & 255
                    for p in (left, min(left + 1, W - 1)))
            total += a + (b - a) * (x - left)
        means.append(total / IN_W)
    norm = math.sqrt(sum(m * m for m in means))
    return [m / norm for m in means]


def check_vectors(frames) -> int:
    n = 0
    for frame in frames:
        for det in frame.detections:
            if det.embedding:
                assert struct.unpack("<3f", det.embedding) == \
                    pytest.approx(expected_vector(frame, det), abs=2e-3)
                n += 1
    return n


def wait_for(predicate, what, timeout_s=30.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, f"timeout waiting for {what}"
        time.sleep(0.02)


@pytest.fixture
def start(tmp_path):
    binary = os.environ.get("VB_STAGE2_RUNTIME_BIN")
    if not binary:
        pytest.skip("VB_STAGE2_RUNTIME_BIN must select a CPU native build")
    import onnx
    from onnx import TensorProto, helper
    shape = helper.make_tensor("shape", TensorProto.INT64, [2], [1, 3])
    graph = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["in"], ["mean"]),
         helper.make_node("Reshape", ["mean", "shape"], ["out"])], "mean",
        [helper.make_tensor_value_info("in", TensorProto.FLOAT, [1, 3, 4, IN_W])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3])], [shape])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, tmp_path / "mean.onnx")
    config = {"model_path": str(tmp_path / "mean.onnx"), "input_hw": [4, IN_W],
              "decoder": "embedding", "dim": 3, "color": "bgr", "scale": 1.0,
              "min_gap_s": 0.1, "min_crop_hw": [2, 2], "backend": "cpu"}
    shards = []

    def run(url, report_lost=True):
        app, publisher = Recorder(), Publisher()
        shard = Shard(0, app, publisher, runtime_argv=[binary, "--ipc-fd", "{fd}"],
                      runtime_cfg={"backend": {"name": "synthetic", "boxes": 4},
                                   "tracker": {"report_lost": report_lost}},
                      state_dir=str(tmp_path), topic_root="vb",
                      restart_backoff_s=0.2, hello_timeout_s=10.0)
        shards.append(shard)
        shard.start()
        shard.add_stream(StreamSpec("cam", url, options={
            "analyzers": [{"name": "stage2", "config": config}]}))
        return app, publisher, shard

    yield run, config
    for shard in shards:
        shard.stop()


@pytest.mark.parametrize("report_lost", [True, False])
def test_vectors_belong_to_their_box_and_stay_out_of_payloads(start, report_lost):
    run, _ = start
    # At seq 50 one box wraps to the other side and leaves a lost track, which
    # the tracker keeps for 15 frames, listed before the box's new track.
    app, publisher, _ = run(f"synthetic://?w={W}&h={H}&fps=25", report_lost)
    wait_for(lambda: app.frames and app.frames[-1].seq >= 90, "90 frames")
    frames = list(app.frames)
    assert check_vectors(frames) >= 20
    sizes = {len(f.detections) for f in frames}
    assert sizes == ({4, 5} if report_lost else {4})
    after_loss = [f for f in frames if 51 <= f.seq <= 64]
    assert check_vectors(after_loss) > 0
    assert any(not d.embedding for f in frames for d in f.detections)
    clocks = [f.monotonic_ms for f in frames]
    assert clocks == sorted(clocks)
    assert all(0 <= d < 10_000 for d in app.delay_ms)

    frame = next(f for f in frames if any(d.embedding for d in f.detections))
    assert "embedding=" not in repr(frame)
    keys = {"track_id", "class_id", "score", "box"}
    assert publisher.payloads
    for payload in [app.frame_payload(frame), *publisher.payloads]:
        text = json.dumps(payload)                  # bytes would raise here
        assert "embedding" not in text and "monotonic" not in text
        assert all(set(d) == keys for d in payload["detections"])


@pytest.mark.parametrize("url", [
    f"synthetic://?w={W}&h={H}&fps=20",
    # No frame for over a second: the change is applied without one.
    f"synthetic://?w={W}&h={H}&read_delay_ms=2500"], ids=["frames", "no-frames"])
def test_refused_change_keeps_the_model_before_and_after_a_restart(start, url):
    run, config = start
    app, _, shard = run(url)
    wait_for(lambda: check_vectors(list(app.frames)), "first vector")
    ctx = shard.contexts[0]
    original = [{"name": "stage2", "config": dict(config)}]
    text = {"model_path": config["model_path"], "input_hw": [4, IN_W],
            "charset": ["", "A", "B"], "backend": "cpu"}
    for change in (text, {**config, "min_gap_s": 0.0}):
        with pytest.raises(ConfigureError, match="cannot be changed on a live stream"):
            ctx.configure_analyzer("stage2", change)
    assert ctx.analyzer_configs(app) == original
    seen = len(app.frames)
    wait_for(lambda: check_vectors(app.frames[seen:]), "vectors after the refusal")

    old_client = shard._client
    old_pid = old_client.pid
    os.kill(old_pid, signal.SIGKILL)
    wait_for(lambda: "reconnecting" in app.states, "exit")
    # Same clock as frame.monotonic_ms. The old process's last frame can still
    # be delivered after this, so a frame's arrival alone proves nothing.
    cut_ms = time.monotonic() * 1000.0
    wait_for(lambda: shard._client not in (None, old_client), "a replacement")
    new_client = shard._client
    assert new_client.proc is not None and new_client.proc.poll() is None
    assert new_client.proc.pid != old_pid
    wait_for(lambda: check_vectors([f for f in list(app.frames)
                                    if f.monotonic_ms > cut_ms]),
             "vectors after the restart")
    time.sleep(1.0)                     # the same replacement stays up
    assert shard._client is new_client and new_client.proc.poll() is None
    assert shard.runtime_restarts == 1
    assert ctx.analyzer_configs(app) == original
