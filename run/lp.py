"""Test log-probabilities of each Model C / control checkpoint (inference only). Run from the repository root."""

import argparse
from pathlib import Path

import numpy as np

from iwildcam.data import crop_task, image_dir_for, load_fold, load_task
from iwildcam.posthoc import load_trained, log_probs
from iwildcam.train_utils import load_config, run_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", metavar="CONFIG:SPLIT:SEED")
    args = parser.parse_args()
    OUT = Path("lp")
    CK = "ckpt"
    OUT.mkdir(exist_ok=True)
    base = load_task(10, 5, image_dir=image_dir_for(224), require_files=True)
    for arg in args.jobs:
        config, split, seed = arg.split(":")
        cfg = load_config(config, {"split": split, "seed": int(seed)})
        out = OUT / f"{run_name(cfg)}.npz"
        if out.exists() or not (Path(CK) / f"{run_name(cfg)}.pt").exists():
            print("skip", out.name, flush=True)
            continue
        task = crop_task(base, split, cfg["crops"])
        fold = load_fold(task, split)
        model = load_trained(cfg, task, CK).cuda().eval()
        lp = log_probs(model, task, fold["test"], cfg["size"], False)
        np.savez_compressed(
            out, lp_test=lp.astype(np.float32), y_test=task.y[fold["test"]], idx_test=fold["test"]
        )
        print(out.name, (lp.argmax(1) == task.y[fold["test"]]).mean(), flush=True)


if __name__ == "__main__":
    main()
