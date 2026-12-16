import tarfile
from zipfile import ZipFile

import pytest

from stage_hcp_motor_pilot import entries, pack


@pytest.mark.parametrize("case", ["complete", "missing", "duplicate", "older"])
def test_motor_allowlist(tmp_path, case):
    source = tmp_path / "source.zip"
    dest = tmp_path / "motor_pilot.bin"
    with ZipFile(source, "w") as z:
        z.writestr("other/identifiers.csv", "never export")
        for name, path in entries():
            if case == "missing" and name == "RL/t.txt":
                continue
            if case == "older":
                path = path.replace("_hp0_clean_rclean_tclean", "")
            z.writestr("sample/Results/" + path, "fixture")
        if case == "duplicate":
            z.writestr("second/" + path, "ambiguous")
    if case != "complete":
        with pytest.raises(ValueError):
            pack(source, dest)
        return
    pack(source, dest)
    with tarfile.open(dest) as t:
        assert len(t.getnames()) == 16
        assert set(t.getnames()) == {name for name, _ in entries()}
        assert all(t.extractfile(i).read() == b"fixture" for i in t)
