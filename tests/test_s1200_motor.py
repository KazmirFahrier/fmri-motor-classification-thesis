import json

import pytest

from build_s1200_motor import build
from s1200_motor import motor_files


def test_motor_scope():
    files = dict(motor_files("000000"))
    assert len(files) == len(set(files.values())) == 16
    for d in ("LR","RL"):
        run = f"tfMRI_MOTOR_{d}"
        prefix = f"HCP_1200/000000/MNINonLinear/Results/{run}/"
        expected = {run+".nii.gz","Movement_Regressors.txt","brainmask_fs.2.nii.gz"}
        expected.update(f"EVs/{label}.txt" for label in ("lh","lf","rh","rf","t"))
        assert {p for k,p in files.items() if k.startswith(d+"/")} == {prefix+p for p in expected}
    with pytest.raises(ValueError):
        list(motor_files("../bad"))


def test_private_notebook(tmp_path):
    folder = tmp_path/"private"
    build(folder,"000000")
    meta = json.loads((folder/"kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["dataset_sources"] and not meta["kernel_sources"]
    code = json.loads((folder/"pilot.ipynb").read_text())
    source = "\n".join("".join(cell["source"]) for cell in code["cells"])
    assert 'get_secret("access key")' in source
    assert 'get_secret("secret access key")' in source
    assert "HCP_AWS_" not in source
    for cell in code["cells"]:
        assert not cell["outputs"]
        compile("".join(cell["source"]), "pilot", "exec")
