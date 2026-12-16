import argparse
import json
from pathlib import Path

import numpy as np

from .train_utils import JSONL, RESULTS, find_result, load_config, run_key, tee_console


def run_one(cfg: dict, run_fold, trainer: str) -> dict:
    """Train and evaluate one config, unless it has already been run.

    Each completed run is appended to `results/runs.jsonl` immediately, so a crash part
    way through a sweep does not lose the runs that finished.

    Args:
        cfg: the run config.

    Returns:
        The result dict, either freshly computed or read back from `results/runs.jsonl`.
    """
    key = run_key(cfg)
    cached = find_result(key, trainer)
    if cached is not None:
        print(
            f"skip (already in {JSONL.name}): {cfg.get('split')} "
            f"{cfg.get('model')} seed={cfg.get('seed')} [{key}]"
        )
        return cached
    res = run_fold(cfg)
    res["run_key"] = key
    res["trainer"] = trainer
    RESULTS.mkdir(parents=True, exist_ok=True)
    with JSONL.open("a") as fh:
        fh.write(json.dumps(res) + "\n")
    return res


def train_cli(run_fold, *, trainer: str, cv=False, checkpoints=True) -> None:
    """Command-line entry point. Runs one config, once per seed, and prints a summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split")
    ap.add_argument("--seed", type=int)
    ap.add_argument(
        "--seeds",
        help="comma-separated seeds, e.g. 0,1,2; runs each and prints the mean and standard deviation",
    )
    ap.add_argument("--epochs", type=int)
    if cv:
        ap.add_argument("--cv-fold", dest="cv_fold", type=int, help="with split cv5: fold 0-4")
    ap.add_argument("--model")
    ap.add_argument("--size", type=int)
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=None)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false", default=None)
    ap.add_argument("--out", help="also write the full result of the last run here")
    ap.add_argument(
        "--log-dir", dest="log_dir", help='where the per-run console log goes; "" turns it off'
    )
    if checkpoints:
        ap.add_argument(
            "--ckpt-dir",
            dest="ckpt_dir",
            help="save the best-validation weights here as <run_name>.pt; unset saves nothing",
        )
    ap.add_argument(
        "--wandb",
        action="store_true",
        default=None,
        help="log to Weights & Biases; seeds of one config share a group",
    )
    a = ap.parse_args()

    cfg = load_config(
        a.config,
        {
            "split": a.split,
            "seed": a.seed,
            "epochs": a.epochs,
            "cv_fold": getattr(a, "cv_fold", None),
            "model": a.model,
            "size": a.size,
            "pretrained": a.pretrained,
            "wandb": a.wandb,
            "log_dir": a.log_dir,
            "ckpt_dir": getattr(a, "ckpt_dir", None),
        },
    )
    if trainer == "pilots.swad":
        supported = {
            "split", "seed", "model", "pretrained", "model_kwargs", "min_per_camera",
            "min_cameras", "size", "height", "image_dir", "epochs", "batch_size",
            "lr", "weight_decay", "swad", "amp", "num_workers", "device", "verbose",
            "pred_dir", "log_dir", "wandb", "wandb_project",
        }
        unsupported = sorted(cfg.keys() - supported)
        if unsupported:
            ap.error(f"Unsupported settings for {trainer}: {', '.join(unsupported)}")
    seed_list = [int(s) for s in a.seeds.split(",")] if a.seeds else [cfg["seed"]]

    skip = {"test_per_class_f1", "test_support", "history", "swad_history", "test_per_camera"}
    scores = []
    for sd in seed_list:
        run_cfg = dict(cfg, seed=sd)
        with tee_console(run_cfg) as log_file:
            res = run_one(run_cfg, run_fold, trainer)
            scores.append(res["test_macro_f1_present"])
            print(json.dumps({k: v for k, v in res.items() if k not in skip}, indent=2))
        if log_file is not None:
            print(f"log: {log_file}")
        if a.out:
            out_path = Path(a.out)
            if len(seed_list) > 1:
                out_path = out_path.with_name(f"{out_path.stem}_s{sd}{out_path.suffix}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(res, indent=2))

    if len(seed_list) > 1 and cfg["split"] != "cv5":
        arr = np.array(scores)
        print(
            f"\n{len(scores)} seeds {seed_list}: test macroF1(present) "
            f"mean {arr.mean():.4f}  std {arr.std():.4f}"
        )
