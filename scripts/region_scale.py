"""Kaggle body for matched regional changes in scaling."""
import base64
import gzip
import hashlib
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import map_coordinates
from threadpoolctl import threadpool_limits

REGIONS = ("motor", "sensory", "visual", "outside", "remaining")
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=4))


def reference(temp, name, digest):
    path = Path(temp) / name
    path.write_bytes(base64.b64decode(REFERENCES[digest], validate=True))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    print("Verified reference", name, flush=True)
    return nib.load(str(path))


def regions(subjects):
    source, = Path("/kaggle/input").rglob("regional.json")
    reg = json.loads(source.read_text())["registration"]
    with TemporaryDirectory() as temp:
        atlas = reference(temp, "res-02_atlas-HOCPA_desc-th25_dseg.nii.gz",
                          "b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41")
        ref = reference(temp, "res-02_desc-brain_T1w.nii.gz",
                        "d61f82b5b17ff0fffb19ddc1566da398cbc7dd335d97e7410f09e9caa0f7b0af")
        assert atlas.shape == ref.shape and np.allclose(atlas.affine, ref.affine)
        labels = np.asarray(atlas.dataobj)
        brain = (np.asarray(ref.dataobj) > 0).astype(np.uint8)
    grid = np.indices(FEATURE_SHAPE).reshape(3, -1).T / (np.array(FEATURE_SHAPE)-1)
    masks = []
    for sub in subjects:
        cfg = reg[sub]
        assert cfg["dice"] >= .70
        tx, center = np.array(cfg["transform"]), np.array(cfg["center"])
        inv = np.linalg.inv(tx[:9].reshape(3, 3))
        # Invert the stored template to participant affine in physical LPS space.
        for run in range(1, 7):
            url = f"{BUCKET}/derivatives/fmriprep/{sub}/{sub}_ses-1_task-motor_run-{run}_space-T1w_desc-preproc_bold_denoised.nii.gz"
            with session.get(url, headers={"Range":"bytes=0-65535"}, stream=True, timeout=90) as r:
                r.raise_for_status()
                with gzip.GzipFile(fileobj=r.raw) as f:
                    h = nib.Nifti1Header.from_fileobj(f)
            ras = nib.affines.apply_affine(h.get_best_affine(), grid*(np.array(h.get_data_shape()[:3])-1))
            if run == 1:
                first = ras
            else:
                np.testing.assert_allclose(ras, first, atol=.1, rtol=0)
        flip = [-1, -1, 1]
        world = ((first*flip-center-tx[9:]) @ inv.T + center)*flip
        ijk = nib.affines.apply_affine(np.linalg.inv(atlas.affine), world).T
        code = map_coordinates(labels, ijk, order=0)
        inside = map_coordinates(brain, ijk, order=0)
        mask = np.select([np.isin(code, [7, 26]), code == 17,
                          np.isin(code, [22, 23, 24, 32, 36, 47, 48]),
                          (inside == 0) & (code == 0)], [0, 1, 2, 3], default=4)
        assert np.unique(mask).size == 5
        masks.append(mask.astype(np.uint8))
        print("verified grids", len(masks), flush=True)
    return np.array(masks)


def decode(a, b, y):
    k, q = a @ a.T, b @ a.T
    out = {}
    for task, mask in (("four", y >= 0), ("arms_binary", y >= 2), ("legs_binary", y < 2)):
        energy = k.diagonal()[mask].mean()
        assert energy > 0 and np.isfinite(energy)
        model = SVC(kernel="precomputed", C=1/energy, random_state=0)
        model.fit(k[mask][:, mask], y[mask])
        scores = model.decision_function(q[:, mask])
        out[task] = scores.argmax(1) if task == "four" else model.classes_[(scores > 0).astype(int)]
    return out


def study():
    x, y, subjects = load()
    masks = regions(subjects)
    counts = np.stack([np.bincount(m) for m in masks])
    raw = x.reshape(len(y), -1).astype(np.float32)
    centered = (x-x.mean(1, keepdims=True)).reshape(raw.shape).astype(np.float32)
    maps = masks.repeat(48, axis=0)
    predictions = {}
    for i, seed in enumerate(seeds):
        people = np.random.default_rng(seed).permutation(62)
        for j in range(6):
            test = np.isin(np.arange(len(y))//48, people[j::6])
            train = ~test
            def evaluate(tag, features):
                for task, p in decode(features[train], features[test], y[train]).items():
                    rows = predictions.setdefault(tag, {}).setdefault(task, np.full((5, len(y)), -1))
                    assert (rows[i, test] == -1).all()
                    rows[i, test] = p

            def features(reference):
                mu = centered[train].mean(0, dtype=float).astype(np.float32)
                sd = reference.std(0, dtype=float)
                sd[sd < 1e-8] = 1
                return ((centered-mu)/sd.astype(np.float32)).astype(float)
            fixed, voxel = features(raw[train]), features(centered[train])
            evaluate("fixed", fixed)
            evaluate("voxel", voxel)
            voxel *= np.linalg.norm(fixed[train])/np.linalg.norm(voxel[train])
            for idx, name in enumerate(REGIONS):
                selected = maps == idx
                evaluate("only_"+name, np.where(selected, voxel, fixed))
                evaluate("except_"+name, np.where(selected, fixed, voxel))
            for key, data in (("fixed", fixed), ("voxel", voxel)):
                evaluate("inside_"+key, np.where(maps == 3, 0., data))
                evaluate("outside_"+key, np.where(maps == 3, data, 0.))
            print("fit", i*6+j+1, flush=True)
    summarize(predictions, y, counts)


def summarize(predictions, y, counts):
    weights = np.random.default_rng(20261228).multinomial(62, np.ones(62)/62, 20000)/62

    def stats(v):
        return dict(mean=float(v.mean()), repeats=v.mean(1).tolist(),
                    ci=np.quantile(weights @ v.mean(0), [.025, .975]).tolist())

    results = {}
    groups = dict(overall=y>=0, arms_binary=y>=2, legs_binary=y<2, left_leg=y==0,
                  right_leg=y==1, forearm=y==2, upper_arm=y==3)
    for metric, mask in groups.items():
        task = metric if metric.endswith("_binary") else "four"
        scores = {}
        for key, items in predictions.items():
            p = items[task]
            assert (p >= 0).all()
            scores[key] = (p[:, mask] == y[mask]).reshape(5, 62, -1).mean(2)
            if metric in EXPECTED and key in EXPECTED[metric]:
                np.testing.assert_allclose(scores[key].mean(1), EXPECTED[metric][key], atol=1e-10, rtol=0)
        effects = {"full": scores["voxel"]-scores["fixed"]}
        for name in REGIONS:
            effects["add_"+name] = scores["only_"+name]-scores["fixed"]
            effects["remove_"+name] = scores["voxel"]-scores["except_"+name]
        for where in ("inside", "outside"):
            effects[where] = scores[where+"_voxel"]-scores[where+"_fixed"]
        results[metric] = dict(scores={k: stats(v) for k,v in scores.items()},
                               effects={k: stats(v) for k,v in effects.items()})
    result = dict(metrics=results, seeds=seeds, participants=62, events=len(y),
                  sizes={name: [int(v.min()), float(v.mean()), int(v.max())]
                         for name,v in zip(REGIONS, counts.T)})
    Path("region_scale.json").write_text(json.dumps(result, indent=2, allow_nan=False))


with threadpool_limits(2):
    study()
