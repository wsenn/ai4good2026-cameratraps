import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from iwildcam.data import FOLDS, load_fold, load_task
from iwildcam.train import evaluate

from .common import Photos, baseline, detected


def main():
    parser = argparse.ArgumentParser(description="Measure test macro F1 on frames with animal boxes.")
    parser.add_argument("--split", required=True, choices=FOLDS)
    parser.add_argument("--checkpoints", required=True, nargs=3, type=Path, metavar=("SEED0", "SEED1", "SEED2"))
    args = parser.parse_args()

    task = load_task(require_files=False)
    rows = detected(task.df.iloc[load_fold(task, args.split)["test"]])
    print(f"{args.split} test frames with boxes {len(rows)}")
    scores = {variant: [] for variant in ("full", "animal", "background")}
    for seed, checkpoint in enumerate(args.checkpoints):
        model = baseline(checkpoint, task.n_classes, args.split, seed)
        for variant, values in scores.items():
            loader = DataLoader(Photos(rows, variant), batch_size=128)
            result = evaluate(model, loader, "cpu", task.n_classes, amp=False)
            values.append(result["macro_f1_present"])
            print(f"{args.split} seed {seed} {variant} f1_box {values[-1]:.6f}", flush=True)
    for variant, values in scores.items():
        print(f"{args.split} {variant} mean f1_box {np.mean(values):.6f}")


if __name__ == "__main__":
    main()
