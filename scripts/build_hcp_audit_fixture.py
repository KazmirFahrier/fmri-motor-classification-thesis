"""Build an isolated Kaggle test using the actual private pilot source."""
import hashlib
import json
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[1] / "findings_2026-08-18_interpretation/kaggle/hcp_motor_pilot/pilot.py"

TEST = """
import tempfile
import tarfile

if not __debug__:
    raise RuntimeError("Assertions required")
rng = np.random.default_rng(20261216)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for direction in ("LR", "RL"):
        folder = root / direction
        folder.mkdir()
        affine = np.diag([2., 2., 2., 1.])
        image = nib.Nifti1Image(rng.normal(size=(4,5,6,284)).astype("f4"), affine)
        image.header.set_zooms((2.,2.,2.,.72))
        nib.save(image, folder / "bold.nii.gz")
        nib.save(nib.Nifti1Image(np.ones((4,5,6),"u1"),affine),folder / "mask.nii.gz")
        np.savetxt(folder / "motion.txt", rng.normal(size=(284,12)))
        for j,key in enumerate(("lh","rh","lf","rf","t")):
            np.savetxt(folder / (key+".txt"), [[4+18*j,12,1],[94+18*j,12,1]])
    with tarfile.open(root/"motor_pilot.bin","w") as archive:
        for path in root.glob("*/*"):
            archive.add(path,arcname=str(path.relative_to(root)))
    main()
    report = json.loads((root/"audit.json").read_text())
    assert report.pop("release") == "HCP YA 2025" and report["passed"]
    report.update(synthetic_only=True,hcp_subjects=0,pilot_sha256=PILOT_HASH)
    for name, file, values in [
        ("overlap","lh.txt", [[4,12,1],[5,12,1]]),
        ("rank","motion.txt", np.zeros((284,6))),
        ("missing_block","rf.txt", [[58,12,1]])]:
        path = root/"LR"/file
        original = path.read_bytes()
        np.savetxt(path,values)
        try:
            check_run(root,"LR")
        except AssertionError:
            report[name+"_rejected"] = True
        else:
            raise RuntimeError(name+" accepted")
        path.write_bytes(original)
    Path("synthetic.json").write_text(json.dumps(report,indent=2))
"""


def build(dest):
    dest.mkdir(exist_ok=False)
    src = SOURCE.read_text()
    code, marker, _ = src.partition('if __name__ == "__main__":')
    if not marker or code.count('Path("/kaggle/input")') != 1 or code.count('Path("audit.json")') != 1:
        raise ValueError("Check pilot entry point")
    code = code.replace('Path("/kaggle/input")', 'root').replace('Path("audit.json")', '(root/"audit.json")')
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    (dest/"fixture.py").write_text(code + TEST.replace("PILOT_HASH",repr(digest)))
    meta = dict(id="kazmirfahrier/thesis-hcp-audit-fixture", title="Thesis HCP Audit Fixture",
                code_file="fixture.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=False, enable_internet=False, dataset_sources=[], kernel_sources=[], competition_sources=[])
    (dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
