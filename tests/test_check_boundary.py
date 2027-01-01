"""Tests for tools/check_boundary.py."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_boundary as cb  # noqa: E402


@pytest.mark.parametrize("path, text", [
    ("a.py", "import retail_core.video\n"),
    ("a.py", "def f():\n    from fire_smoke_core.smoother import X\n"),
    ("a.py", "import importlib\nimportlib.import_module('core_parking')\n"),
    ("a.py", "ROOT = '/home/someone/x'\n"),
    ("a.py", "import importlib\nimportlib.import_module(name='fire_smoke_core')\n"),
    ("a.py", "from importlib import import_module as load\nload('retail_core')\n"),
    ("a.py", "MODEL = f'/home/{user}/model'\n"),
    ("a.py", "open('../retail-vision/core-py/model')\n"),
    ("a.py", "open(f'{root}/retail-vision/core-py/model')\n"),
    ("a.sh", "#!/bin/sh\ncd /home/test\n"),
    ("a.sh", "cp ../retail-vision/x .\n"),
    (".github/workflows/x.yml", "run: python -m retail_core.app\n"),
    ("a.cpp", '#include "../retail_core/x.h"\n'),
    ("a.h", 'const char* p = "/home/someone/x";\n'),
    ("CMakeLists.txt", "add_test(NAME t COMMAND t ../core-py/retail_core/x.json)\n"),
    ("docker/base-x.Dockerfile", "COPY core-py/retail_core /app\n")])
def test_dependencies_are_reported(path, text):
    assert len(cb.problems(path, text)) == 1


@pytest.mark.parametrize("path, text", [
    ("a.py", '"""Derived from retail_core/tracker.py."""\n# see fire_smoke_core\nimport vision_base\n'),
    ("a.py", "TOPIC = '/site/retail-vision/status'\nALIAS = f'{site}/retail-vision/results'\n"),
    ("a.sh", "# copied from /home/x/retail_core\nmosquitto_sub -t 'site/retail-vision/#'\n"),
    ("a.cpp", '// core-py/retail_core/tracker.py\n/* #include "retail_core/x.h"\n/home/x */\n'),
    ("CMakeLists.txt", "# was core-py/retail_core\nproject(vb)\n"),
    ("README.md", "moved from retail-vision\n")])
def test_history_in_prose_is_allowed(path, text):
    assert cb.problems(path, text) == []


def test_repository_is_clean(capsys):
    assert cb.main() == 0, capsys.readouterr().out
