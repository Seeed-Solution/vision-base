"""The frozen-surface check notices changes, and the schema samples give fixed results."""
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_frozen_surface as cfs  # noqa: E402

CURRENT = {path: (ROOT / path).read_bytes() for path in cfs.SAME_BYTES}


def test_changing_only_a_signature_is_reported():
    assert cfs.file_errors(CURRENT, CURRENT) == []
    changed = CURRENT[cfs.C_API].replace(b"size_t err_cap", b"int err_cap", 1)
    assert changed != CURRENT[cfs.C_API]
    assert cfs.file_errors(CURRENT, CURRENT | {cfs.C_API: changed}) == [f"{cfs.C_API} differs from the baseline"]


@pytest.mark.parametrize("soname, missing, errors", [
    (cfs.SONAME, 0, 0), ("libvb_algo_c.so.2", 0, 1), (cfs.SONAME, 1, 1)])
def test_library_exports_and_soname(tmp_path, soname, missing, errors):
    names = sorted(set(re.findall(rb"\b(vb_pipe_\w+)\(", CURRENT[cfs.C_API])))
    assert len(names) == 7
    (tmp_path / "x.c").write_bytes(b"".join(b"int %s(void) { return 0; }\n" % name for name in names[missing:]))
    subprocess.run(["cc", "-shared", "-fPIC", f"-Wl,-soname,{soname}", "-o", tmp_path / "x.so", tmp_path / "x.c"], check=True)
    assert len(cfs.library_errors(str(tmp_path / "x.so"), CURRENT[cfs.C_API])) == errors


# Line 6 of the invalid commands (add_stream without url) passes vb.command/1; the
# supervisor refuses it (control.py), so the schema is left as released.
@pytest.mark.parametrize("sample, lines, refused", [
    ("command_valid", 6, set()), ("ack_valid", 5, set()),
    ("command_invalid", 10, {1, 2, 3, 4, 5, 7, 8, 9, 10}), ("ack_invalid", 9, set(range(1, 10)))])
def test_each_sample_line_has_its_expected_result(sample, lines, refused):
    result = subprocess.run([sys.executable, ROOT / "contracts/validate_vb.py", sample.split("_")[0],
                             ROOT / f"contracts/fixtures/vb/{sample}.jsonl"], capture_output=True, text=True)
    assert {int(n) for n in re.findall(r"^\[(\d+)\]", result.stdout, re.M)} == refused
    assert result.stdout.splitlines()[-1].endswith(f"checked={lines} invalid={len(refused)}")
    assert result.returncode == (1 if refused else 0)
