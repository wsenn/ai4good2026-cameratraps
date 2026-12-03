"""Standard-setup runs scored four ways: full / clean test, per frame / per burst. cwd = modelC worktree.
Clean test = the multi-species bursts removed (lists of the team's filtered_test folders).
Per burst = one prediction per burst (burst mean), truth = the most frequent species of the burst.
Writes run/std_probs/<name>_<split>.npz and run/std_clean.json."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
sys.path.insert(0, ".")
from torch.utils.data import DataLoader
from iwildcam.data import ImageDataset, build_transform, crop_task, image_dir_for, load_fold, load_task
from iwildcam.posthoc import load_trained
from iwildcam.train_utils import load_config
SEED, dev = 2, "cuda"
M = Path("/zfs/ai4good/groups/camera-traps/groupB/yeyang/tmp/slides/materials_2026-11-19")
MULTI = {"official_ood": M / "filtered_test/multi_species_bursts.csv", "random_burst": M / "filtered_test_id/multi_species_bursts.csv"}
PROBS = Path("run/std_probs"); PROBS.mkdir(exist_ok=True)
def f1(y, p): return float(f1_score(y, p, average="macro", labels=np.unique(y)))
def scores(p, y, burst, has_box, multi):
    _, inv = np.unique(burst, return_inverse=True); nb = inv.max() + 1
    s = np.zeros((nb, p.shape[1])); np.add.at(s, inv, p)
    part = np.zeros_like(s); np.add.at(part, inv, p * has_box[:, None])
    s = np.where((np.bincount(inv, weights=has_box, minlength=nb) > 0)[:, None], part, s)
    bp = s.argmax(1)                                                  # burst prediction
    cnt = np.zeros((nb, p.shape[1])); np.add.at(cnt, (inv, y), 1); bt = cnt.argmax(1)   # most frequent label
    keep = ~np.isin(burst, multi); bkeep = np.zeros(nb, bool); bkeep[inv[keep]] = True
    return {"n_frames": int(len(y)), "n_frames_clean": int(keep.sum()), "n_bursts": int(nb), "n_bursts_clean": int(bkeep.sum()),
            "full_frame_single": f1(y, p.argmax(1)), "full_frame_burst": f1(y, bp[inv]), "full_perburst": f1(bt, bp),
            "clean_frame_single": f1(y[keep], p.argmax(1)[keep]), "clean_frame_burst": f1(y[keep], bp[inv][keep]),
            "clean_perburst": f1(bt[bkeep], bp[bkeep])}
# usage: std_clean.py [name:seed[:split] ...]; default = the four standard runs with seed 2. No split = both splits.
BOTH = ("official_ood", "random_burst")
JOBS = [(a.split(":")[0], int(a.split(":")[1]), tuple(a.split(":")[2:]) or BOTH) for a in sys.argv[1:]] or [(n, SEED, BOTH) for n in ("baseline", "crops", "crops_ra_cb", "modelC")]
def main():
    base = load_task(10, 5, image_dir=image_dir_for(448), require_files=True)
    out = json.loads(Path("run/std_clean.json").read_text()) if Path("run/std_clean.json").exists() else {}
    for name, seed, splits in JOBS:
        tag = name if seed == SEED else f"{name}_seed{seed}"
        for split in splits:
            full = name == "baseline"
            cfg = load_config("configs/reference.yaml" if full else f"configs/std/{name}.yaml", {"split": split, "seed": seed})
            if full: cfg["ckpt_dir"] = "/zfs/ai4good/groups/camera-traps/groupB/checkpoints"
            ctask = crop_task(base, split, "crops_s448")
            task = ctask if cfg.get("crops") else base; fold = load_fold(task, split)   # a full-photo run has no "crops" key
            cidx = load_fold(ctask, split)["test"]
            assert (ctask.df["image_id"].iloc[cidx].to_numpy() == task.df["image_id"].iloc[fold["test"]].to_numpy()).all()
            idx = fold["test"]; df = task.df.iloc[idx]
            f = PROBS / f"{tag}_{split}.npz"
            if f.exists(): p = np.load(f)["p"].astype(np.float64)
            else:
                try: model = load_trained(cfg, task, cfg["ckpt_dir"]).eval().to(dev)
                except FileNotFoundError as e: print("missing", name, split, flush=True); continue
                tf = build_transform(cfg["size"], False, model.mean, model.std); ps = []
                with torch.inference_mode():
                    for xb, _, _ in DataLoader(ImageDataset(task, idx, tf), batch_size=int(os.environ.get("STD_BS", 128)), num_workers=8):
                        ps.append(model(xb.to(dev)).float().softmax(1).cpu())
                p = torch.cat(ps).numpy().astype(np.float64)
                np.savez_compressed(f, p=p.astype(np.float32), image_id=df["image_id"].to_numpy().astype(str))
            has_box = ctask.df.iloc[cidx]["file_name"].str.startswith("crops_s448/").to_numpy().astype(float)
            multi = pd.read_csv(MULTI[split])["burst_id"].to_numpy()
            burst = df["burst_id"].to_numpy(); assert np.isin(multi, burst).all(), "burst ids do not match"
            out[f"{tag}|{split}"] = r = scores(p, task.y[idx], burst, has_box, multi)
            print(tag, split, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
            Path("run/std_clean.json").write_text(json.dumps(out, indent=1))
    print("ALL DONE", flush=True)
if __name__ == "__main__": main()
