import numpy as np
from build_s1200_transfer import build
from s1200_transfer import Y, partition, summarize, analyze


def test_private_build(tmp_path):
    dest = tmp_path / "private"
    build(dest, [f"{i:06d}" for i in range(100)])
    notebook = (dest / "transfer.ipynb").read_text()
    assert "def fetch(subject)" in notebook and "return [extract(" in notebook
    assert "run_transfer([" in notebook


def test_design():
    train, test = partition(100)
    assert not set(train) & set(test)
    assert len(train)==60 and len(test)==40
    assert (Y[0]==Y[1]).sum()==1
    assert Y[0,2]==Y[1,2]=="t"


def test_position_and_signal():
    pos = np.broadcast_to(np.eye(10),(100,2,10,10))
    signal = np.broadcast_to(Y[...,None]==np.unique(Y),(100,2,10,5)).astype(float)
    data = dict.fromkeys(["raw","run","detrend","motion","timing","2.0","2.8","4.0"],signal)
    data["position"] = pos
    for k in (5,4):
        result = summarize(analyze(data,k))
        if k == 5:
            assert np.isclose(result["position"]["mean"],.1)
        else:
            assert max(result["position"]["directions"]) <= 1/8
        assert result["run"]["mean"]==1
        assert result["run_gain"]["holm"] is None
        assert result["smooth_gain"]["ci"]==[0,0]
