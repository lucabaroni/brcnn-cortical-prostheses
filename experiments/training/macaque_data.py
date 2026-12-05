"""Prepare source-subject data without fitting anything to validation/test responses."""

import ast
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


SESSIONS = [
    "3631896544452",
    "3632669014376",
    "3632932714885",
    "3633364677437",
    "3634055946316",
    "3634142311627",
    "3634658447291",
    "3634744023164",
    "3635178040531",
    "3635949043110",
    "3636034866307",
    "3636552742293",
    "3637161140869",
    "3637248451650",
    "3637333931598",
    "3637760318484",
    "3637851724731",
    "3638367026975",
    "3638456653849",
    "3638885582960",
    "3638373332053",
    "3638541006102",
    "3638802601378",
    "3638973674012",
    "3639060843972",
    "3639406161189",
    "3640011636703",
    "3639664527524",
    "3639492658943",
    "3639749909659",
    "3640095265572",
    "3631807112901",
]


def neuron_split(counts, seed=2026):
    counts = np.asarray(counts)
    exact = counts * 0.7
    allocation = np.floor(exact).astype(int)
    remainder = int(round(exact.sum())) - int(allocation.sum())
    order = np.argsort(-(exact - allocation), kind="stable")
    allocation[order[:remainder]] += 1
    rng = np.random.default_rng(seed)
    train, val, offset = [], [], 0
    for n, k in zip(counts, allocation):
        perm = rng.permutation(n) + offset
        train.extend(perm[:k].tolist())
        val.extend(perm[k:].tolist())
        offset += int(n)
    return np.array(sorted(train)), np.array(sorted(val))


def training_stats(targets, mask, rows, neurons):
    y = targets[np.ix_(rows, neurons)]
    m = mask[np.ix_(rows, neurons)]
    n = m.sum(0)
    if np.any(n < 2):
        raise ValueError(
            "Training neurons need at least two observed training responses."
        )
    mean = (y * m).sum(0, dtype=np.float64) / n
    var = (((y - mean) ** 2) * m).sum(0) / n
    if np.any(var <= 0):
        raise ValueError("A training neuron has zero response variance.")
    return mean.astype("float32"), np.sqrt(var).astype("float32")


def prepare(output, data_root=None, preferences=None):
    from skimage.transform import rescale
    from PIL import Image
    from experiments.encoding.models_and_meis import load_neuron_preferences

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "data.pt").exists():
        raise FileExistsError(
            "Prepared cache already exists; use it or choose a new output directory."
        )
    data_root = Path(data_root or ROOT / "v1_data").resolve()
    preferences = Path(preferences or ROOT / "data/macaque_preferences.h5").resolve()
    metadata, sources, reserved = [], [], set()
    records, global_offset = [], 0
    for session in SESSIONS:
        path = data_root / "train" / session
        md = json.loads((path / "meta_data.json").read_text())
        n = md["num_units"]
        metadata.append(
            {
                "session_id": session,
                "subject_id": md["subject_id"],
                "units": n,
                "global_start": global_offset,
            }
        )
        # Read only image IDs from either subject's test set, never test responses.
        reserved.update(
            pd.read_csv(
                data_root / "test" / session / "responses.csv", usecols=["image_id"]
            )["image_id"].astype(int)
        )
        if md["subject_id"] == 31:
            sources.append((session, n, global_offset))
            for j, unit in enumerate(md["unit_ids"]):
                records.append(
                    {
                        "subject_id": 31,
                        "session_id": session,
                        "unit_id": int(unit),
                        "global_h5_index": global_offset + j,
                        "source_index": len(records),
                    }
                )
        global_offset += n
    assert len(records) == 238 and global_offset == 458
    train_neurons, val_neurons = neuron_split([n for _, n, _ in sources])
    assert len(train_neurons) == 167 and len(val_neurons) == 71
    frames, image_set, files = [], set(), []
    for session, n, _ in sources:
        path = data_root / "train" / session / "responses.csv"
        print("Reading source responses", session, flush=True)
        frame = pd.read_csv(path)
        if frame["image_id"].duplicated().any():
            raise ValueError("Unexpected repeat in the source non-test partition.")
        ids = frame["image_id"].to_numpy(dtype=int)
        responses = np.asarray(
            [ast.literal_eval(v) for v in frame["responses"]], dtype=np.float32
        )
        assert (
            responses.ndim == 3 and responses.shape[1] == n and responses.shape[2] >= 12
        )
        responses = responses[:, :, :12].sum(-1)
        keep = np.array([int(i) not in reserved for i in ids])
        ids, responses = ids[keep], responses[keep]
        image_set.update(ids.tolist())
        frames.append((ids, responses))
        files.append({"path": str(path), "sha256": sha256(path)})
    image_ids = np.array(sorted(image_set), dtype=np.int64)
    targets = np.zeros((len(image_ids), 238), dtype=np.float32)
    observed = np.zeros_like(targets, dtype=bool)
    offset = 0
    for (ids, y), (_, n, _) in zip(frames, sources):
        rows = np.searchsorted(image_ids, ids)
        targets[rows, offset : offset + n] = y
        observed[rows, offset : offset + n] = True
        offset += n
    perm = np.random.default_rng(1000).permutation(len(image_ids))
    cut = int(0.8 * len(perm))
    train_rows, val_rows = np.sort(perm[:cut]), np.sort(perm[cut:])
    train_rows = train_rows[observed[np.ix_(train_rows, train_neurons)].any(1)]
    val_rows = val_rows[observed[np.ix_(val_rows, val_neurons)].any(1)]
    mean, std = training_stats(targets, observed, train_rows, train_neurons)
    train_targets = (targets[:, train_neurons] - mean) / std
    train_targets[~observed[:, train_neurons]] = 0

    def read_image(i):
        path = data_root / "images" / f"{i:06d}.png"
        with Image.open(path) as image:
            raw = np.asarray(image.convert("L"), dtype=np.float32)[70:-70, 70:-70]
        img = rescale(
            raw, 0.5, mode="reflect", anti_aliasing=False, preserve_range=True
        )
        return torch.from_numpy(img[None]), sha256(path)

    images, image_hashes = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count, (image, digest) in enumerate(pool.map(read_image, image_ids), 1):
            images.append(image)
            image_hashes.append(digest)
            if count % 2000 == 0:
                print("Prepared images", count, "/", len(image_ids), flush=True)
    images = torch.stack(images)
    assert tuple(images.shape[1:]) == (1, 46, 46)
    image_mean = images[train_rows].mean().item()
    image_std = images[train_rows].std().item()
    images = (images - image_mean) / image_std
    xyz = torch.stack(list(load_neuron_preferences(str(preferences))), -1)
    prefs = xyz[[r["global_h5_index"] for r in records]]
    assert torch.isfinite(prefs).all()
    for r in records:
        r["partition"] = "train" if r["source_index"] in train_neurons else "validation"
    manifest = {
        "schema_version": 1,
        "source_subject_id": 31,
        "target_subject_id": 30,
        "neuron_split_seed": 2026,
        "image_split_seed": 1000,
        "train_neurons": train_neurons.tolist(),
        "validation_neurons": val_neurons.tolist(),
        "train_image_ids": image_ids[train_rows].tolist(),
        "validation_image_ids": image_ids[val_rows].tolist(),
        "reserved_test_image_ids": sorted(reserved),
        "neurons": records,
        "preferences": str(preferences),
        "preferences_sha256": sha256(preferences),
        "source_response_files": files,
        "image_ids": image_ids.tolist(),
        "image_sha256": image_hashes,
        "preprocessing": {
            "crop": 70,
            "scale": 0.5,
            "time_bins": list(range(12)),
            "image_mean": image_mean,
            "image_std": image_std,
            "training_response_mean": mean.tolist(),
            "training_response_std": std.tolist(),
        },
        "validation_targets": "raw responses; no validation-fitted statistics used in training",
        "test_responses_loaded": False,
    }
    write_json(output / "manifest.json", manifest)
    cache = {
        "images": images,
        "targets": torch.from_numpy(targets),
        "mask": torch.from_numpy(observed),
        "train_targets": torch.from_numpy(train_targets),
        "preferences": prefs,
        "train_rows": torch.from_numpy(train_rows),
        "val_rows": torch.from_numpy(val_rows),
        "train_neurons": torch.from_numpy(train_neurons),
        "val_neurons": torch.from_numpy(val_neurons),
        "manifest_sha256": sha256(output / "manifest.json"),
    }
    torch.save(cache, output / "data.pt.tmp")
    (output / "data.pt.tmp").replace(output / "data.pt")
    print(
        "Prepared",
        len(train_rows),
        "training images,",
        len(val_rows),
        "validation images;",
        len(train_neurons),
        "/",
        len(val_neurons),
        "neurons",
        flush=True,
    )
