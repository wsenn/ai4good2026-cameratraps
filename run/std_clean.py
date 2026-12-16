"""Compute frame and burst scores on the full and single-species test sets."""

import argparse
import json
import os
from functools import cache
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from iwildcam.data import (
    ImageDataset,
    build_transform,
    crop_task,
    image_dir_for,
    load_fold,
    load_task,
)
from iwildcam.posthoc import load_trained
from iwildcam.train_utils import load_config

SEED, dev = 2, "cuda"
PROBS = Path("run/std_probs")
BOTH = ("official_ood", "random_burst")


def f1(y, p):
    return float(f1_score(y, p, average="macro", labels=np.unique(y)))


def scores(p, y, burst, has_box):
    bursts, inv = np.unique(burst, return_inverse=True)
    shape = (len(bursts), p.shape[1])
    totals = np.zeros(shape)
    np.add.at(totals, inv, p)
    detected = np.zeros(shape)
    np.add.at(detected, inv, p * has_box[:, None])
    use_boxes = np.bincount(inv, weights=has_box) > 0
    prediction = np.where(use_boxes[:, None], detected, totals).argmax(1)

    counts = np.zeros(shape)
    np.add.at(counts, (inv, y), 1)
    truth = counts.argmax(1)
    clean = np.count_nonzero(counts, axis=1) == 1
    keep = clean[inv]
    single = p.argmax(1)
    grouped = prediction[inv]
    return {
        "n_frames": len(y),
        "n_frames_clean": int(keep.sum()),
        "n_bursts": len(bursts),
        "n_bursts_clean": int(clean.sum()),
        "full_frame_single": f1(y, single),
        "full_frame_burst": f1(y, grouped),
        "full_perburst": f1(truth, prediction),
        "clean_frame_single": f1(y[keep], single[keep]),
        "clean_frame_burst": f1(y[keep], grouped[keep]),
        "clean_perburst": f1(truth[clean], prediction[clean]),
    }


@cache
def expected_test_ids(split):
    task = load_task(10, 5, require_files=False)
    return task.df.iloc[load_fold(task, split)["test"]]["image_id"].to_numpy().astype(str)


def check_test_ids(split, ids):
    expected = expected_test_ids(split)
    if not np.array_equal(expected, ids):
        raise ValueError(
            f"{split}: expected {len(expected)} test image IDs in metadata order, got {len(ids)}. "
            "Check the prepared images and prediction cache."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="*", metavar="NAME:SEED[:SPLIT]")
    args = parser.parse_args()
    PROBS.mkdir(exist_ok=True)
    jobs = []
    for arg in args.jobs:
        name, seed, *splits = arg.split(":")
        jobs.append((name, int(seed), splits or BOTH))
    if not jobs:
        jobs = [(name, SEED, BOTH) for name in ("baseline", "crops", "crops_ra_cb", "modelC")]
    base = load_task(10, 5, image_dir=image_dir_for(448), require_files=True)
    out = (
        json.loads(Path("run/std_clean.json").read_text()) if Path("run/std_clean.json").exists() else {}
    )
    for name, seed, splits in jobs:
        tag = name if seed == SEED else f"{name}_seed{seed}"
        for split in splits:
            full = name == "baseline"
            cfg = load_config(
                "configs/reference.yaml" if full else f"configs/std/{name}.yaml",
                {"split": split, "seed": seed},
            )
            if full:
                cfg["ckpt_dir"] = "ckpt_std"
            ctask = crop_task(base, split, "crops_s448")
            task = ctask if cfg.get("crops") else base
            fold = load_fold(task, split)
            cidx = load_fold(ctask, split)["test"]
            idx = fold["test"]
            df = task.df.iloc[idx]
            check_test_ids(split, df["image_id"].to_numpy().astype(str))
            if full:
                check_test_ids(split, ctask.df.iloc[cidx]["image_id"].to_numpy().astype(str))
            f = PROBS / f"{tag}_{split}.npz"
            if f.exists():
                with np.load(f) as saved:
                    check_test_ids(split, saved["image_id"])
                    p = saved["p"].astype(np.float64)
            else:
                model = load_trained(cfg, task, cfg["ckpt_dir"]).eval().to(dev)
                tf = build_transform(cfg["size"], False, model.mean, model.std)
                ps = []
                with torch.inference_mode():
                    for xb, _, _ in DataLoader(
                        ImageDataset(task, idx, tf),
                        batch_size=int(os.environ.get("STD_BS", 128)),
                        num_workers=8,
                    ):
                        ps.append(model(xb.to(dev)).float().softmax(1).cpu())
                p = torch.cat(ps).numpy().astype(np.float64)
                np.savez_compressed(
                    f, p=p.astype(np.float32), image_id=df["image_id"].to_numpy().astype(str)
                )
            has_box = (
                ctask.df.iloc[cidx]["file_name"].str.startswith("crops_s448/").to_numpy().astype(float)
            )
            burst = df["burst_id"].to_numpy()
            out[f"{tag}|{split}"] = r = scores(p, task.y[idx], burst, has_box)
            print(
                tag,
                split,
                {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()},
                flush=True,
            )
            Path("run/std_clean.json").write_text(json.dumps(out, indent=1))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
