"""Private Kaggle only. Never return exception details containing object keys."""
import logging
import re
import tempfile
import hashlib


def motor_files(subject):
    if not re.fullmatch("[0-9]{6}", subject):
        raise ValueError("Invalid pilot identifier")
    for direction in ("LR", "RL"):
        run = "tfMRI_MOTOR_" + direction
        prefix = f"HCP_1200/{subject}/MNINonLinear/Results/{run}/"
        files = {"motion.txt": "Movement_Regressors.txt",
                 "mask.nii.gz": "brainmask_fs.2.nii.gz"}
        files.update({k+".txt": "EVs/"+k+".txt" for k in ("lf","rf","lh","rh","t")})
        files["bold.nii.gz"] = run+".nii.gz"
        for name, suffix in files.items():
            yield direction+"/"+name, prefix+suffix


def pilot(subject):
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    from kaggle_secrets import UserSecretsClient

    if not __debug__:
        raise RuntimeError("Assertions required")
    logging.getLogger("botocore").setLevel(logging.ERROR)
    report = dict(release="S1200", classification=False, objects=0, passed=False)
    try:
        secrets = UserSecretsClient()
        key = secrets.get_secret("HCP_AWS_ACCESS_KEY_ID").strip()
        secret = secrets.get_secret("HCP_AWS_SECRET_ACCESS_KEY").strip()
        if not key or not secret:
            raise ValueError()
    except Exception:
        return dict(report, status="attach_hcp_secrets")
    s3 = boto3.client("s3", region_name="us-east-1",
                      aws_access_key_id=key, aws_secret_access_key=secret,
                      config=Config(signature_version="s3v4", retries={"max_attempts":3}))
    bucket = "hcp-openaccess"
    try:
        report["status"] = "checking_motor_objects"
        plan = []
        for local, key in motor_files(subject):
            meta = s3.head_object(Bucket=bucket, Key=key)
            size = meta["ContentLength"]
            if not 0 < size <= (2**30 if local.endswith("bold.nii.gz") else 2**24):
                return dict(report, status="unexpected_size")
            plan.append((local, key, size, meta["ETag"]))
        report["bytes"] = sum(p[2] for p in plan)
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp)
            report["status"] = "fetching"
            for local,key,size,etag in plan:
                path = root / local
                path.parent.mkdir(exist_ok=True)
                response = s3.get_object(Bucket=bucket, Key=key, IfMatch=etag)
                digest = hashlib.md5(usedforsecurity=False)
                with response["Body"] as stream, path.open("xb") as out:
                    for chunk in iter(lambda: stream.read(2**20), b""):
                        digest.update(chunk)
                        out.write(chunk)
                tag = etag.strip('"')
                if path.stat().st_size != size or (re.fullmatch("[0-9a-f]{32}",tag)
                                                  and tag != digest.hexdigest()):
                    return dict(report,status="integrity_error")
                report["objects"] += 1
            report["status"] = "checking_geometry_and_design"
            runs = [check_run(root,d) for d in ("LR","RL")]
            assert runs[0][0] == runs[1][0] and np.allclose(runs[0][1],runs[1][1])
        return dict(report,status="eligible_pilot",passed=True,runs=2,blocks=20)
    except ClientError as exc:
        return dict(report,http=exc.response["ResponseMetadata"]["HTTPStatusCode"])
    except Exception as exc:
        return dict(report,problem=type(exc).__name__)
