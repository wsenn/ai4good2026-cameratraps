"""Burst averaging for the standard-setup runs (ResNet50, 448 px, seed 2). cwd = modelC worktree.
Usage: python run/std_burst.py   -> writes run/std_results.json
The full-photo baseline (reference.yaml, seed 2) is scored with the same burst rule."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
sys.path.insert(0, ".")
from torch.utils.data import DataLoader
from iwildcam.data import ImageDataset, build_transform, crop_task, image_dir_for, load_fold, load_task
from iwildcam.posthoc import load_trained
from iwildcam.train_utils import load_config
SEED, dev = 2, "cuda"
def f1(y, p): return float(f1_score(y, p, average="macro", labels=np.unique(y)))
def group_mean(p, g, only):
    _, inv = np.unique(g, return_inverse=True)
    s = np.zeros((inv.max() + 1, p.shape[1])); np.add.at(s, inv, p)
    part = np.zeros_like(s); np.add.at(part, inv, p * only[:, None])
    s = np.where((np.bincount(inv, weights=only, minlength=len(s)) > 0)[:, None], part, s)
    n = np.where(np.bincount(inv, weights=only, minlength=len(s)) > 0, np.bincount(inv, weights=only, minlength=len(s)),
                 np.bincount(inv, minlength=len(s)))
    return (s / n[:, None])[inv]
base = load_task(10, 5, image_dir=image_dir_for(448), require_files=True)
out = {}
for name in ("baseline", "crops", "crops_ra_cb", "modelC"):
    for split in ("random_burst", "official_ood"):
        full = name == "baseline"
        cfg = load_config("configs/reference.yaml" if full else f"configs/std/{name}.yaml", {"split": split, "seed": SEED})
        if full: cfg["ckpt_dir"] = "/zfs/ai4good/groups/camera-traps/groupB/checkpoints"
        ctask = crop_task(base, split, "crops_s448")      # same rows and order as the full-photo task
        task = base if full else ctask; fold = load_fold(task, split)
        cidx = load_fold(ctask, split)["test"]            # crop training adds rows, so row numbers differ
        assert (ctask.df["image_id"].iloc[cidx].to_numpy() == task.df["image_id"].iloc[fold["test"]].to_numpy()).all()
        try: model = load_trained(cfg, task, cfg["ckpt_dir"]).eval().to(dev)
        except FileNotFoundError as e: print("missing", name, split, e); continue
        tf = build_transform(cfg["size"], False, model.mean, model.std)
        idx = fold["test"]; df = task.df.iloc[idx]
        has_box = ctask.df.iloc[cidx]["file_name"].str.startswith("crops_s448/").to_numpy().astype(float)
        ps = []
        with torch.inference_mode():
            for xb, _, _ in DataLoader(ImageDataset(task, idx, tf), batch_size=128, num_workers=8):
                ps.append(model(xb.to(dev)).float().softmax(1).cpu())
        p = torch.cat(ps).numpy(); y = task.y[idx]
        r = {"n": int(len(y)), "per_picture": f1(y, p.argmax(1)),
             "burst": f1(y, group_mean(p, df["burst_id"].to_numpy(), has_box).argmax(1))}
        out[f"{name}|{split}"] = r; print(name, split, r, flush=True)
        Path("run/std_results.json").write_text(json.dumps(out, indent=1))
