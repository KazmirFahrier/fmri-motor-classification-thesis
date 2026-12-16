"""One private pilot only. Never stage the full BALSA archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import zipfile

KERNEL = Path(__file__).resolve().parents[1] / "findings_2026-08-18_interpretation/kaggle/hcp_motor_pilot"
DATASET = "kazmirfahrier/hcp-ya-motor-pilot-20261216"
JOB = "kazmirfahrier/thesis-hcp-motor-pilot"


def entries():
    for direction in ("LR","RL"):
        run = "tfMRI_MOTOR_" + direction
        names = {"bold.nii.gz": run + "_hp0_clean_rclean_tclean.nii.gz",
                 "mask.nii.gz": "brainmask_fs.2.nii.gz", "motion.txt": "Movement_Regressors.txt"}
        names.update({k+".txt": "EVs/"+k+".txt" for k in ("lf","rf","lh","rh","t")})
        for dest, source in names.items():
            yield direction + "/" + dest, run + "/" + source


def pack(archive, dest):
    with zipfile.ZipFile(archive) as z, tarfile.open(dest,"x") as out:
        total = 0
        for name, suffix in entries():
            matches = [i for i in z.infolist() if ("/"+i.filename).endswith("/"+suffix)]
            if len(matches)!=1 or matches[0].file_size<=0:
                raise ValueError("Missing or ambiguous input: "+name)
            info = tarfile.TarInfo(name)
            info.size = matches[0].file_size
            total += info.size
            if total > 4*1024**3:
                raise ValueError("Unexpected motor subset size")
            with z.open(matches[0]) as src:
                out.addfile(info,src)


def kaggle(*args):
    p = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=3600)
    if p.returncode:
        raise RuntimeError("Kaggle operation failed: "+" ".join(args[:2]))
    return p.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--submit-private",action="store_true",required=True)
    args = parser.parse_args()
    os.umask(0o077)
    src = args.archive.resolve()
    if not re.fullmatch(r"[0-9]{6}_Task3TRecommended\.zip",src.name):
        raise ValueError("Expected a single BALSA recommended task package")
    meta = json.loads((KERNEL/"kernel-metadata.json").read_text())
    if not (meta["id"]==JOB and meta["is_private"] is True and meta["enable_internet"] is False
            and meta["dataset_sources"]==[DATASET] and not meta["kernel_sources"]):
        raise ValueError("Private standalone kernel required")
    checksum = Path(str(src)+".md5")
    stop = time.monotonic()+24*3600
    print("Waiting for completed archive and BALSA MD5",flush=True)
    while not (src.is_file() and checksum.is_file()):
        if time.monotonic()>=stop:
            raise TimeoutError("No completed download in 24 hours")
        time.sleep(30)
    expected = re.findall(r"\b[a-fA-F0-9]{32}\b",checksum.read_text())
    with src.open("rb") as f:
        if len(expected)!=1 or hashlib.file_digest(f,"md5").hexdigest()!=expected[0].lower():
            raise ValueError("Archive checksum mismatch")
    print("Checksum verified",flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        pack(src,folder/"motor_pilot.bin")
        metadata = dict(id=DATASET,title="HCP YA Motor Pilot 20261216",
                        licenses=[{"name":"other"}],
                        description="Private research only. WU-Minn HCP Open Access Data Use Terms apply. Do not redistribute.")
        (folder/"dataset-metadata.json").write_text(json.dumps(metadata))
        # Kaggle creates a private dataset by default. Never pass the public flag.
        response = kaggle("datasets","create","-p",tmp,"-q")
        if "error" in response.lower() or "exist" in response.lower():
            raise RuntimeError("Fresh private upload not confirmed")
        print("Submitted private pilot",flush=True)
        for _ in range(60):
            state = kaggle("datasets","status",DATASET).lower()
            if re.search(r"\bready\b",state):
                break
            time.sleep(20)
        else:
            raise TimeoutError("Dataset not ready")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("kernel-metadata.json","pilot.py"):
            shutil.copyfile(KERNEL/name,Path(tmp)/name)
        print(kaggle("kernels","push","-p",tmp),flush=True)
    for _ in range(60):
        state = kaggle("kernels","status",JOB).lower()
        if "complete" in state:
            print("Private audit finished; retrieve audit.json for verification",flush=True)
            return
        if "error" in state or "cancel" in state:
            raise RuntimeError("Private audit stopped")
        time.sleep(20)
    raise TimeoutError("Check private kernel status")


if __name__ == "__main__":
    main()
