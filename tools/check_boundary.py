#!/usr/bin/env python3
"""The base must not depend on the applications built on it.

Checks what runs or builds, not prose: Python imports and dynamic imports,
#include lines, CMake, Dockerfile, shell and workflow commands, and paths to
applications or home directories.  Comments, docstrings and MQTT topics may name
an application.
"""
import ast
from pathlib import Path
import re
import subprocess
import sys

PACKAGES = "retail_core|fire_smoke_core|fire_smoke_app|violence_core|core_parking"
REPOS = "retail-vision|fire-smoke-vision|violence-vision|edge-parking-vision"
APP = re.compile(rf"\b({PACKAGES}|{REPOS})\b")
PACKAGE = re.compile(rf"\b({PACKAGES})\b")
# A file path, as opposed to a topic such as site/retail-vision/status.
PATH = re.compile(rf"(?<![\w.])/(home|Users)/|(\.\.?|~)/([^\s\"']*/)?({REPOS})\b|\b({PACKAGES})/"
                  rf"|\b({REPOS})/(core-\w+|contracts|docker|tools)\b")
C_COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.S)
SELF_TEST = "tests/test_check_boundary.py"      # holds the samples that must be reported


def python_problems(text: str):
    nodes = list(ast.walk(ast.parse(text)))
    docstrings = {id(node.value) for node in nodes if isinstance(node, ast.Expr)}
    importers = {"import_module", "__import__"} | {
        alias.asname for node in nodes if isinstance(node, ast.ImportFrom) and node.module == "importlib"
        for alias in node.names if alias.name == "import_module" and alias.asname}
    for node in nodes:
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in importers:
            values = node.args + [keyword.value for keyword in node.keywords]
            names = [value.value for value in values if isinstance(value, ast.Constant) and isinstance(value.value, str)]
        for name in names:
            if PACKAGE.fullmatch(name.split(".")[0]):
                yield node.lineno, f"imports {name}"
        # The literal parts of an f-string are constants too.
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docstrings and PATH.search(node.value)):
            yield node.lineno, f"path outside this repository {node.value!r}"


def problems(path: str, text: str) -> list[tuple[int, str]]:
    name, suffix = Path(path).name, Path(path).suffix
    if suffix == ".py":
        return list(python_problems(text))
    if suffix in {".c", ".cpp", ".cu", ".h", ".hpp"}:
        # Blank the comments, keep strings and line numbers.
        text = C_COMMENT_OR_STRING.sub(lambda m: m[0] if m[0][0] == '"' else "\n" * m[0].count("\n"), text)
        bad = re.compile(rf"{PATH.pattern}|#\s*include.*{APP.pattern}")
    elif suffix == ".cmake" or name == "CMakeLists.txt" or "Dockerfile" in name:
        text, bad = re.sub("#.*", "", text), re.compile(f"{PATH.pattern}|{APP.pattern}")
    elif suffix in {".sh", ".yml", ".yaml"}:
        text, bad = re.sub(r"(?m)(^|\s)#.*", "", text), re.compile(f"{PATH.pattern}|{PACKAGE.pattern}")
    else:
        return []
    return [(number, f"refers outside this repository: {line.strip()}")
            for number, line in enumerate(text.split("\n"), 1) if bad.search(line)]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    listed = subprocess.run(["git", "-C", root, "ls-files", "-z"], check=True, capture_output=True, text=True).stdout
    found = [f"{path}:{line}: {message}" for path in listed.split("\0")[:-1]
             if "third_party/" not in path and path != SELF_TEST
             for line, message in problems(path, (root / path).read_text(errors="replace"))]
    print("\n".join(found) or "boundary OK")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
