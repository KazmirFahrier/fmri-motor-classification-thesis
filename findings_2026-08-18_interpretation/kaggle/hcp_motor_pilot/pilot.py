"""Private eligibility checks only. Do not export any individual records."""
import json
import platform
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy
from scipy.stats import gamma


def check_run(root, direction):
    base = root / direction
    scan = nib.load(base / "bold.nii.gz")
    mask = nib.load(base / "mask.nii.gz")
    assert scan.shape[:3] == mask.shape and np.allclose(scan.affine, mask.affine)
    n = scan.shape[3]
    spacing = scan.header.get_zooms()
    tr = float(spacing[3])
    assert np.allclose(spacing[:3], 2) and np.isclose(tr, .72)
    assert np.isfinite(scan.affine).all()
    m = mask.get_fdata(dtype=np.float32)
    assert np.isfinite(m).all() and (m > 0).any()
    motion = np.loadtxt(base / "motion.txt")
    assert motion.shape in [(n, 6), (n, 12)] and np.isfinite(motion).all()
    motion = motion[:, :6]
    events = []
    for key in ("lh", "rh", "lf", "rf", "t"):
        ev = np.loadtxt(base / (key + ".txt"), ndmin=2)
        assert ev.shape == (2,3) and np.isfinite(ev).all() and np.allclose(ev[:,2],1)
        events.extend(ev[:,:2].tolist())
    events.sort()
    dt = tr / 16
    t = np.arange(0,32,dt)
    h = gamma.pdf(t,6) - gamma.pdf(t,16)/6
    grid = np.arange(n*16)*dt
    regressors = []
    end = 0
    for start,duration in events:
        assert end <= start < start + duration <= tr*n
        end = start + duration
        box = ((grid >= start) & (grid < end)).astype(float)
        regressors.append(np.convolve(box, h/h.sum())[:len(grid):16])
    task = np.stack(regressors,axis=1)
    nuisance = np.column_stack((motion, np.diff(motion,axis=0,prepend=motion[:1]),
                                np.ones(n), np.linspace(-1,1,n)))
    for target in task.T:
        x = np.column_stack((target,task.sum(1)-target,nuisance))
        assert np.linalg.matrix_rank(x) == x.shape[1]
    # One run fits in Kaggle RAM. No outcome or feature extraction here.
    data = scan.get_fdata(dtype=np.float32, caching="unchanged")
    assert np.isfinite(data).all() and data.std() > 0
    return scan.shape,scan.affine


def main():
    files = list(Path("/kaggle/input").rglob("motor_pilot.bin"))
    if files:
        import tarfile
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(files[0]) as bundle:
                assert len(files)==1 and len(bundle.getmembers()) == 16
                for item in bundle:
                    assert item.isfile() and item.name.split("/")[0] in ("LR","RL")
                    bundle.extract(item, path=tmp, filter="data")
            runs = [check_run(Path(tmp),d) for d in ("LR","RL")]
    else:
        raise ValueError("Expected one intact pilot bundle")
    assert runs[0][0] == runs[1][0] and np.allclose(runs[0][1],runs[1][1])
    Path("audit.json").write_text(json.dumps(dict(release="HCP YA 2025",runs=2,
        blocks=20,passed=True,classification=False,python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__,nibabel=nib.__version__),indent=2))


if __name__ == "__main__":
    main()
