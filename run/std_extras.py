"""CPU extras for the standard-setup Model C (ResNet50, 448 px, seed 2). Run from the repository root.
Usage: python -m run.std_extras infer SPLIT fp32|int8 [N_LIMIT] -> run/std_extras/<split>-<mode>.npz
       python -m run.std_extras bench                           -> run/std_extras/bench.json
       python -m run.std_extras score                           -> run/std_extras/scores.json"""

import argparse
import copy
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from run.std_clean import check_test_ids

OUT = Path("run/std_extras")
SEED, SIZE, SPLITS = 2, 448, {"random_burst": "ID", "official_ood": "OOD"}
UNSURE = 0.2


def f1(y, p):
    return float(f1_score(y, p, average="macro", labels=np.unique(y)))


def burst_mean(p, burst, has_box):
    """Mean probability of the burst over its pictures with a box; over all pictures if none has a box."""
    _, inv = np.unique(burst, return_inverse=True)
    all_sum = np.zeros((inv.max() + 1, p.shape[1]))
    np.add.at(all_sum, inv, p)
    box_sum = np.zeros_like(all_sum)
    np.add.at(box_sum, inv, p * has_box[:, None])
    n_all = np.bincount(inv, minlength=len(all_sum))
    n_box = np.bincount(inv, weights=has_box, minlength=len(all_sum))
    m = np.where((n_box > 0)[:, None], box_sum / np.maximum(n_box, 1)[:, None], all_sum / n_all[:, None])
    return m[inv]


def load(split):
    from iwildcam.data import crop_task, image_dir_for, load_fold, load_task
    from iwildcam.posthoc import load_trained
    from iwildcam.train_utils import load_config

    cfg = load_config("configs/std/modelC.yaml", {"split": split, "seed": SEED})
    task = crop_task(
        load_task(10, 5, image_dir=image_dir_for(SIZE), require_files=True), split, "crops_s448"
    )
    fold = load_fold(task, split)
    check_test_ids(split, task.df.iloc[fold["test"]]["image_id"].to_numpy().astype(str))
    return cfg, task, fold, load_trained(cfg, task, cfg["ckpt_dir"]).eval()


def to_int8(model, task, fold, tf):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    from torch.utils.data import DataLoader

    from iwildcam.data import ImageDataset

    torch.backends.quantized.engine = "x86"
    cal = np.random.default_rng(0).choice(fold["train"], 500, replace=False)
    q = prepare_fx(
        copy.deepcopy(model).eval(), get_default_qconfig_mapping("x86"), (torch.randn(1, 3, SIZE, SIZE),)
    )
    with torch.inference_mode():
        for xb, _, _ in DataLoader(ImageDataset(task, cal, tf), batch_size=32, num_workers=8):
            q(xb)
    return convert_fx(q)


def infer(split, mode, lim):
    from torch.utils.data import DataLoader

    from iwildcam.data import ImageDataset, build_transform

    torch.set_num_threads(24)
    cfg, task, fold, model = load(split)
    tf = build_transform(cfg["size"], False, model.mean, model.std)
    m = to_int8(model, task, fold, tf) if mode == "int8" else model
    idx = fold["test"][:lim]
    df = task.df.iloc[idx]
    ps = []
    t0 = time.time()
    with torch.inference_mode():
        for xb, _, _ in DataLoader(ImageDataset(task, idx, tf), batch_size=64, num_workers=8):
            ps.append(m(xb).float().softmax(1))
    p = torch.cat(ps).numpy().astype(np.float32)
    y = task.y[idx]
    f = OUT / f"{split}-{mode}{'-lim' if lim else ''}.npz"
    np.savez_compressed(
        f,
        p=p,
        y=y,
        image_id=df["image_id"].to_numpy().astype(str),
        burst=df["burst_id"].to_numpy(),
        has_box=df["file_name"].str.startswith("crops_s448/").to_numpy(),
    )
    print(
        f.name,
        len(y),
        "rows",
        f"{time.time() - t0:.0f}s",
        "per_picture F1",
        round(f1(y, p.argmax(1)), 4),
        flush=True,
    )


def bench():
    """1 thread, batch 1, 448 px. Median and minimum of 40 timed calls after 10 warm-up calls."""
    from iwildcam.data import build_transform

    torch.set_num_threads(1)
    cfg, task, fold, model = load("official_ood")
    q = to_int8(model, task, fold, build_transform(cfg["size"], False, model.mean, model.std))
    x = torch.randn(1, 3, SIZE, SIZE)
    out = {}
    for name, m in (("fp32", model), ("int8", q)):
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        with torch.inference_mode():
            for _ in range(10):
                m(x)
            ts = []
            for _ in range(40):
                t0 = time.perf_counter()
                m(x)
                ts.append((time.perf_counter() - t0) * 1000)
        out[name] = {
            "ms_median": float(np.median(ts)),
            "ms_min": float(np.min(ts)),
            "mb": buf.getbuffer().nbytes / 1e6,
        }
        print(name, out[name], flush=True)
    (OUT / "bench.json").write_text(json.dumps(out, indent=1))


def score():
    out = {}
    for split, lab in SPLITS.items():
        for mode in ("fp32", "int8"):
            f = OUT / f"{split}-{mode}.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            y, p = z["y"], z["p"].astype(np.float64)
            check_test_ids(split, z["image_id"])
            b = burst_mean(p, z["burst"], z["has_box"].astype(float))
            pred = b.argmax(1)
            conf = b.max(1)
            keep = conf >= np.quantile(conf, UNSURE)
            out[f"{mode}|{lab}"] = {
                "n": int(len(y)),
                "per_picture_f1": f1(y, p.argmax(1)),
                "per_picture_acc": float((p.argmax(1) == y).mean()),
                "burst_f1": f1(y, pred),
                "burst_acc": float((pred == y).mean()),
                "sure_f1": f1(y[keep], pred[keep]),
                "sure_acc": float((pred[keep] == y[keep]).mean()),
                "sure_share": float(keep.mean()),
                "unsure_acc": float((pred[~keep] == y[~keep]).mean()),
            }
            print(mode, lab, {k: round(v, 4) for k, v in out[f"{mode}|{lab}"].items()}, flush=True)
    (OUT / "scores.json").write_text(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    inference = commands.add_parser("infer")
    inference.add_argument("split", choices=SPLITS)
    inference.add_argument("mode", choices=["fp32", "int8"])
    inference.add_argument("limit", nargs="?", type=int)
    commands.add_parser("bench")
    commands.add_parser("score")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "infer":
        infer(args.split, args.mode, args.limit)
    elif args.cmd == "bench":
        bench()
    else:
        score()


if __name__ == "__main__":
    main()
