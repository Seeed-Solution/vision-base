#!/usr/bin/env python3
"""Compare the public surface with the one extracted from retail-vision (see ORIGIN.md).

  check_frozen_surface.py LIBVB_ALGO_C.so

The baseline comes from a fixed commit, so regenerating a file here cannot hide a
change.  The stable surface may grow; the C headers, health schema, export list
and SONAME must stay as they are within this base major.
"""
import json
from pathlib import Path
import re
import subprocess
import sys

import vb_stable_surface

BASELINE = "1d2ed7161e196ef0a381b2765bd0276830ada637"
SNAPSHOT = "contracts/stable-surface.json"
C_API = "core-cpp/vb/include/vb/vb_c_api.h"
SAME_BYTES = ("contracts/vb-healthz.schema.json", C_API, "core-cpp/vb/include/vb/vb_analyzer_abi.h",
              "core-cpp/vb/src/vb_algo_c.map")
SONAME = "libvb_algo_c.so.1"


def run(*command) -> bytes:
    return subprocess.run(command, check=True, capture_output=True).stdout


def file_errors(frozen: dict[str, bytes], current: dict[str, bytes]) -> list[str]:
    return [f"{path} differs from the baseline" for path in SAME_BYTES if frozen[path] != current[path]]


def library_errors(library: str, header: bytes) -> list[str]:
    functions = set(re.findall(r"\b(vb_pipe_\w+)\(", header.decode()))
    exported = {line.split()[-1] for line in run("nm", "-D", "--defined-only", library).decode().splitlines()}
    soname = re.findall(r"\(SONAME\).*\[(.*)\]", run("readelf", "-d", library).decode())
    errors = [f"{name} is not exported" for name in sorted(functions - exported)]
    return errors + ([] if soname == [SONAME] else [f"SONAME is {soname}, expected {SONAME}"])


def main(library: str) -> str | int:
    root = Path(__file__).resolve().parents[1]
    frozen = {path: run("git", "-C", root, "cat-file", "blob", f"{BASELINE}:{path}") for path in (*SAME_BYTES, SNAPSHOT)}
    errors, _ = vb_stable_surface.compare(json.loads(frozen[SNAPSHOT]), vb_stable_surface.build_snapshot(root))
    errors += file_errors(frozen, {path: (root / path).read_bytes() for path in SAME_BYTES})
    errors += library_errors(library, frozen[C_API])
    if errors:
        return "\n".join(errors)
    print("frozen surface OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
