#!/usr/bin/env python3
"""Check that this version and the previous release, 0.2.0, work together.

  check_compat.py BUILD_DIR        # a build of core-cpp/vb with the C API

Builds 0.2.0 from its commit and runs both directions: Python package against
vb-runtime, and C programs against libvb_algo_c.so.1.  Also asks CMake which
version requests the installed package satisfies.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS, PREVIOUS_COMMIT = "0.2.0", "1d2ed7161e196ef0a381b2765bd0276830ada637"

CLIENT = """
import sys, vision_base
from vision_base.embed import Runtime
from vision_base.types import FrameResult
with Runtime.from_config(sys.argv[1]) as runtime:
    runtime.add_stream("cam", "synthetic://?w=320&h=240&fps=30&boxes=2")
    frames = 0
    for item in runtime.results(timeout_s=10.0):
        frames += isinstance(item, FrameResult)
        if frames == 10:
            break
    print(vision_base.__version__, runtime._client.hello.runtime_version, frames, vision_base.__file__)
"""
PROGRAM = """
#include <stdio.h>
#include "vb/vb_c_api.h"
int main(void) {
    char err[256] = "", out[4096] = "";
    size_t len = 0;
    vb_c_frame_meta meta = {0};
    vb_c_det det = {0};
    meta.seq = 7; meta.t_mono_s = 1.0;
    meta.src_w = meta.src_h = meta.model_w = meta.model_h = 640;
    det.cx = 0.25f; det.cy = det.w = det.h = 0.5f; det.score = 0.9f; det.class_id = 3;
    vb_pipe* pipe = vb_pipe_create("{\\"tracker\\": {\\"min_hits\\": 1}, \\"analyzers\\": []}", err, sizeof err);
    int ok = pipe && vb_pipe_step(pipe, &meta, &det, 1, out, sizeof out, &len, err, sizeof err) == VB_C_OK;
    printf("%d %s%s\\n", vb_pipe_api_version(), out, err);
    vb_pipe_destroy(pipe);
    return !ok;
}
"""


def run(*command, **env) -> str:
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True, timeout=600,
                            env=os.environ | {name: str(value) for name, value in env.items()})
    if result.returncode:
        sys.exit(f"{' '.join(map(str, command))}\n{result.stdout}{result.stderr}")
    return result.stdout.strip()


def expect(what: str, actual, wanted) -> None:
    if actual != wanted:
        sys.exit(f"FAIL {what}: {actual!r}, expected {wanted!r}")
    print(f"ok   {what}")


def find_vb(project: Path, request: str, prefix: Path, **env) -> tuple[str, str, str]:
    """(vb_FOUND, vb_VERSION, vb_DIR) of a find_package that looks only in `prefix`."""
    project.mkdir(exist_ok=True)
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(probe CXX)\n"
        f'find_package(vb {request} CONFIG QUIET PATHS "{prefix}" NO_DEFAULT_PATH)\n'
        'message(STATUS "result|${vb_FOUND}|${vb_VERSION}|${vb_DIR}|")\n')
    output = run("cmake", "--fresh", "-S", project, "-B", project / "build", **env)
    return tuple(next(line for line in output.splitlines() if "result|" in line).split("|")[1:4])


def main(build: Path) -> None:
    current = run(build / "vb-runtime", "--version").split()[0]
    major, minor, _ = current.split(".")
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        source = subprocess.run(["git", "-C", ROOT, "archive", PREVIOUS_COMMIT, "core-cpp/vb", "core-py/vision_base"],
                                check=True, capture_output=True).stdout
        (tmp / "old").mkdir()
        subprocess.run(["tar", "-x", "-C", tmp / "old"], input=source, check=True)
        old = tmp / "old/build"
        run("cmake", "-S", tmp / "old/core-cpp/vb", "-B", old, "-DCMAKE_BUILD_TYPE=Release", "-DVB_BACKENDS=",
            "-DVB_TESTS=OFF", "-DVB_WITH_TLS=OFF")
        run("cmake", "--build", old, "--parallel", "4", "--target", "vb-runtime", "vb_algo_c")
        sides = {PREVIOUS: (tmp / "old", old), current: (ROOT, build)}
        expect("two different versions", len(sides), 2)
        pairs = ((PREVIOUS, current), (current, PREVIOUS))

        config = tmp / "config.json"
        config.write_text(json.dumps({"schema": "vb.config/1", "device_id": "compat",
                                      "backend": {"name": "synthetic", "model_path": "/dev/null"}}))
        for package, runtime in pairs:
            path = sides[package][0] / "core-py"
            result = run(sys.executable, "-c", CLIENT, config, PYTHONPATH=path, VB_RUNTIME_BIN=sides[runtime][1] / "vb-runtime")
            expect(f"package {package} with vb-runtime {runtime}", result,
                   f"{package} {runtime} 10 {path / 'vision_base/__init__.py'}")

        (tmp / "program.c").write_text(PROGRAM)
        outputs = set()
        for linked, loaded in (*pairs, (current, current)):
            source_dir, libraries = sides[linked]
            run("cc", "-I", source_dir / "core-cpp/vb/include", tmp / "program.c", "-o", tmp / "program",
                "-L", libraries, "-lvb_algo_c")
            needed = [line for line in run("readelf", "-d", tmp / "program").splitlines() if "libvb_algo_c" in line]
            expect(f"program built with {linked} needs libvb_algo_c.so.1", "[libvb_algo_c.so.1]" in needed[0], True)
            library = (sides[loaded][1] / "libvb_algo_c.so.1").resolve().name
            expect(f"  and loads {loaded}", library, f"libvb_algo_c.so.{loaded}")
            outputs.add(run(tmp / "program", LD_LIBRARY_PATH=sides[loaded][1]))
        expect("same result from every pair", len(outputs), 1)
        expect("  with the detection tracked", '"track_id":1' in outputs.pop(), True)

        prefix, other = tmp / "prefix", tmp / "other"
        run("cmake", "--install", build, "--prefix", prefix)
        run("cmake", "--install", old, "--prefix", other)
        for request, accepted in ((PREVIOUS, True), (f"{current} EXACT", True), (f"{PREVIOUS} EXACT", False),
                                  (f"{major}.{int(minor) + 1}.0", False)):
            # An installed 0.2.0 elsewhere must not answer for this one.
            found, version, directory = find_vb(tmp / "project", request, prefix, CMAKE_PREFIX_PATH=other)
            if accepted:
                expect(f"find_package(vb {request}) accepted", (found, version, directory),
                       ("1", current, str(prefix / "lib/cmake/vb")))
            else:
                expect(f"find_package(vb {request}) refused", found, "0")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
