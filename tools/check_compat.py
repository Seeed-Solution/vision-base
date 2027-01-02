#!/usr/bin/env python3
"""Check what this version does together with the releases before it.

  check_compat.py BUILD_DIR        # a build of core-cpp/vb with the C API

Builds 0.2.0 and 0.2.1 from their commits and runs each against this version, in
both directions.  The Python package and vb-runtime must refuse each other, and
say why; C programs and libvb_algo_c.so.1 must work.  Also asks CMake which
version requests the installed packages satisfy.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = {"0.2.0": "1d2ed7161e196ef0a381b2765bd0276830ada637",
            "0.2.1": "856f12c51eef1337e23a2f375f95ce9f3394180c"}

CLIENT = """
import sys, vision_base
from vision_base.embed import Runtime
from vision_base.runtime_client import RuntimeError_
from vision_base.types import FrameResult
print(vision_base.__version__, vision_base.__file__)
runtime = Runtime.from_config(sys.argv[1])
try:
    runtime.start()
except RuntimeError_ as exc:
    print("refused:", exc)
    sys.exit()
try:
    runtime.add_stream("cam", "synthetic://?w=320&h=240&fps=30&boxes=2")
    frames = 0
    for item in runtime.results(timeout_s=10.0):
        frames += isinstance(item, FrameResult)
        if frames == 10:
            break
    print(runtime._client.hello.runtime_version, "sent", frames)
finally:
    runtime.stop()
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


def build_release(version: str, directory: Path) -> tuple[Path, Path]:
    """(sources, build directory) of a release."""
    source = subprocess.run(["git", "-C", ROOT, "archive", PREVIOUS[version], "core-cpp/vb", "core-py/vision_base"],
                            check=True, capture_output=True).stdout
    directory.mkdir()
    subprocess.run(["tar", "-x", "-C", directory], input=source, check=True)
    build = directory / "build"
    run("cmake", "-S", directory / "core-cpp/vb", "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DVB_BACKENDS=",
        "-DVB_TESTS=OFF", "-DVB_WITH_TLS=OFF")
    run("cmake", "--build", build, "--parallel", "4", "--target", "vb-runtime", "vb_algo_c")
    expect(f"{version} built from its commit", run(build / "vb-runtime", "--version").split()[0], version)
    return directory, build


def check_python(tmp: Path, sides: dict, pairs: list) -> None:
    config = tmp / "config.json"
    config.write_text(json.dumps({"schema": "vb.config/1", "device_id": "compat",
                                  "backend": {"name": "synthetic", "model_path": "/dev/null"}}))
    for package, runtime in (*((version, version) for version in sides), *pairs):
        path = sides[package][0] / "core-py"
        result = run(sys.executable, "-c", CLIENT, config, PYTHONPATH=path, VB_RUNTIME_BIN=sides[runtime][1] / "vb-runtime")
        if package == runtime:
            what, outcome = "receives frames from", f"{runtime} sent 10"
        else:
            what, outcome = "refuses", (f"refused: runtime_version {runtime} is incompatible with "
                                        f"vision_base {package} (major.minor mismatch, §6.14)")
        expect(f"package {package} {what} vb-runtime {runtime}", result.splitlines(),
               [f"{package} {path / 'vision_base/__init__.py'}", outcome])


def check_c(tmp: Path, sides: dict, pairs: list, current: str) -> None:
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


def check_cmake(tmp: Path, sides: dict, current: str) -> None:
    prefixes = {version: tmp / f"prefix-{version}" for version in sides}
    for version, prefix in prefixes.items():
        run("cmake", "--install", sides[version][1], "--prefix", prefix)
    major, minor, _ = current.split(".")
    requests = [(current, f"{major}.{minor}", True), (current, f"{current} EXACT", True),
                (current, f"{major}.{int(minor) + 1}.0", False)]
    for version in PREVIOUS:
        requests += [(current, version, False), (version, version, True), (version, current, False)]
    for installed, request, accepted in requests:
        # Another installation that would satisfy the request must not answer.
        others = ";".join(str(prefix) for version, prefix in prefixes.items() if version != installed)
        found, version, directory = find_vb(tmp / "project", request, prefixes[installed], CMAKE_PREFIX_PATH=others)
        what = f"find_package(vb {request}) with {installed} installed"
        if accepted:
            expect(f"{what}: accepted", (found, version, directory),
                   ("1", installed, str(prefixes[installed] / "lib/cmake/vb")))
        else:
            expect(f"{what}: refused", found, "0")


def main(build: Path) -> None:
    current = run(build / "vb-runtime", "--version").split()[0]
    expect("this version is a new one", current in PREVIOUS, False)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        sides = {version: build_release(version, tmp / version) for version in PREVIOUS}
        sides[current] = (ROOT, build)
        pairs = [pair for version in PREVIOUS for pair in ((version, current), (current, version))]
        check_python(tmp, sides, pairs)
        check_c(tmp, sides, pairs, current)
        check_cmake(tmp, sides, current)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
