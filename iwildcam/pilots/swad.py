"""Full-frame SWAD and frozen BatchNorm comparisons."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..cli import train_cli
from ..data import image_dir_for, load_fold, load_task, make_loaders
from ..models import build_model
from ..optimization import AMP_DTYPE
from ..swad import LossValley, ParameterAverage
from ..train import evaluate, update_bn
from ..train_utils import (
    PRED_DIR,
    config_key,
    fmt_secs,
    group_name,
    per_camera_scores,
    progress,
    run_key,
    set_seed,
    wandb_run,
)


def run_fold(cfg: dict) -> dict:
    """Train one model on one fold and score it on the test split.

    Trains for `cfg["epochs"]`. The default path evaluates the best-validation checkpoint;
    when ``swad.enabled`` is true, parameters are sampled after every optimizer step and
    the validation-loss valley average is evaluated instead.

    Args:
        cfg: the run config. See `configs/fast.yaml` for every key it reads.

    Returns:
        Scores, per-camera scores, the per-epoch history, and the identifying keys. Test
        predictions are written to `cfg["pred_dir"]` separately.
    """
    started = time.time()
    set_seed(cfg["seed"])
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg.get("amp", True)) and device == "cuda"

    task = load_task(cfg.get("min_per_camera", 10), cfg.get("min_cameras", 5),
                     image_dir=cfg.get("image_dir") or image_dir_for(cfg["height"]),
                     require_files=True)
    fold = load_fold(task, cfg["split"])
    loaders = make_loaders(task, fold, cfg["batch_size"], cfg.get("size", 448),
                           cfg.get("num_workers", 8))
    print(f"{task.summary()}\nfold {cfg['split']}: "
          + "  ".join(f"{k}={len(v):,}" for k, v in fold.items()), flush=True)
    log = wandb_run(cfg)

    model = build_model(cfg["model"], task.n_classes,
                        pretrained=cfg.get("pretrained", True),
                        **cfg.get("model_kwargs", {})).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 1e-4))
    crit = nn.CrossEntropyLoss()

    swad_cfg = cfg.get("swad") or {}
    if not isinstance(swad_cfg, dict):
        raise ValueError("swad must be a mapping of SWAD settings")
    swad_enabled = bool(swad_cfg.get("enabled", False))
    checkpoint_steps = int(swad_cfg.get("checkpoint_steps", 100))
    if swad_enabled and checkpoint_steps < 1:
        raise ValueError("swad.checkpoint_steps must be positive")
    valley = (LossValley(int(swad_cfg.get("n_converge", 3)),
                         int(swad_cfg.get("n_tolerance", 6)),
                         float(swad_cfg.get("tolerance_ratio", 0.3)))
              if swad_enabled else None)
    segment = ParameterAverage() if swad_enabled else None

    best, best_state = {"macro_f1_present": -1.0}, None
    hist, swad_hist = [], []
    global_step = 0
    total_steps = cfg["epochs"] * len(loaders["train"])
    stop_training = False
    verbose = cfg.get("verbose", True)
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_started = time.time()
        model.train()
        total, seen = 0.0, 0
        bar = progress(loaders["train"],
                       f"epoch {epoch}/{cfg['epochs']}" if verbose else None)
        for xb, yb, domain in bar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=amp):
                loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            global_step += 1
            if segment is not None:
                segment.update(model, global_step)
            total += loss.item() * len(yb)
            seen += len(yb)
            bar.set_postfix_str(f"loss {total / seen:.3f}", refresh=False)

            if (swad_enabled
                    and (global_step % checkpoint_steps == 0
                         or global_step == total_steps)):
                val = evaluate(model, loaders["val"], device, task.n_classes, amp,
                               desc="val" if verbose else None)
                assert valley is not None and segment is not None
                valley.update(segment, val["loss"])
                swad_hist.append({"step": global_step, "epoch": epoch,
                                  "val_loss": val["loss"],
                                  "val_macro_f1_present": val["macro_f1_present"]})
                if val["macro_f1_present"] > best["macro_f1_present"]:
                    best = val
                log.log({"swad/val_loss": val["loss"],
                         "swad/val_macro_f1_present": val["macro_f1_present"],
                         "epoch": epoch}, step=global_step)
                if verbose:
                    print(f"  SWAD step {global_step:5d}  val loss {val['loss']:.3f}  "
                          f"macroF1(present) {val['macro_f1_present']:.3f}", flush=True)
                segment = ParameterAverage()
                stop_training = valley.dead
                if stop_training:
                    print(f"  SWAD loss valley ended at step "
                          f"{valley.average.end_step}; stopping early", flush=True)
                    break
                model.train()

        if not swad_enabled or not swad_hist or swad_hist[-1]["epoch"] != epoch:
            val = evaluate(model, loaders["val"], device, task.n_classes, amp,
                           desc="val" if verbose else None)
        hist.append({"epoch": epoch, "loss": total / max(seen, 1),
                     "val_macro_f1_present": val["macro_f1_present"],
                     "val_loss": val["loss"],
                     "seconds": round(time.time() - epoch_started, 1)})
        log.log({**hist[-1], "lr": cfg["lr"],
                 "val_accuracy": val["accuracy"]},
                step=global_step if swad_enabled else epoch)
        if val["macro_f1_present"] > best["macro_f1_present"]:
            best = val
            if not swad_enabled:
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"  epoch {epoch:2d}  loss {hist[-1]['loss']:.3f}  "
                  f"val macroF1(present) {val['macro_f1_present']:.3f}  "
                  f"{fmt_secs(hist[-1]['seconds'])}", flush=True)
        if stop_training:
            break

    averaging = None
    if swad_enabled:
        assert valley is not None
        averaged = valley.finalize()
        averaged.copy_to(model)
        bn_setting = swad_cfg.get("bn_update_steps", 500)
        bn_steps = update_bn(model, loaders["train"], device, amp,
                             max_steps=None if bn_setting is None else int(bn_setting))
        averaging = {**valley.summary(), "bn_update_steps": bn_steps}
        print(f"SWAD average: steps {averaging['start_step']}-"
              f"{averaging['end_step']} ({averaging['n_averaged']} samples); "
              f"BatchNorm updated for {bn_steps} batches", flush=True)
        selected_val = evaluate(model, loaders["val"], device, task.n_classes, amp,
                                desc="SWAD val" if verbose else None)
    elif best_state is not None:
        model.load_state_dict(best_state)
        selected_val = best
    else:
        selected_val = best
    test = evaluate(model, loaders["test"], device, task.n_classes, amp,
                    desc="test" if verbose else None)

    test_cam = task.camera[fold["test"]]
    per_cam = per_camera_scores(test["_pred"], test["_true"], test_cam)

    pred_dir = Path(cfg.get("pred_dir", PRED_DIR))
    pred_dir.mkdir(parents=True, exist_ok=True)
    tag = (f"{cfg['split']}_{cfg['model']}_s{cfg['seed']}_sz{cfg.get('size', 448)}"
           f"_{'pre' if cfg.get('pretrained', True) else 'scratch'}_e{cfg['epochs']}"
           f"_{run_key(cfg)[:8]}")
    np.savez_compressed(pred_dir / f"{tag}.npz", pred=test["_pred"], true=test["_true"],
                        camera=test_cam, index=fold["test"])

    log.log({"test_macro_f1_present": test["macro_f1_present"],
             "test_macro_f1": test["macro_f1"], "test_accuracy": test["accuracy"],
             "val_macro_f1_present": selected_val["macro_f1_present"],
             "val_macro_f1_present_best_checkpoint": best["macro_f1_present"],
             "seconds": round(time.time() - started, 1)})
    log.finish()

    return {
        "config_key": config_key(cfg), "group": group_name(cfg),
        "split": cfg["split"], "model": cfg["model"],
        "pretrained": bool(cfg.get("pretrained", True)), "seed": cfg["seed"],
        "size": cfg.get("size", 448), "height": cfg["height"],
        "epochs": cfg["epochs"], "batch_size": cfg["batch_size"], "n_params": n_params,
        "seconds": round(time.time() - started, 1),
        "min_per_camera": cfg.get("min_per_camera", 10),
        "min_cameras": cfg.get("min_cameras", 5),
        "n_classes": task.n_classes,
        "n_train": len(fold["train"]), "n_val": len(fold["val"]),
        "n_test": len(fold["test"]),
        "val_macro_f1_present": selected_val["macro_f1_present"],
        "test_macro_f1": test["macro_f1"],
        "test_macro_f1_present": test["macro_f1_present"],
        "test_accuracy": test["accuracy"],
        "test_n_classes_present": test["n_classes_present"],
        "test_per_class_f1": test["per_class_f1"], "test_support": test["support"],
        "test_per_camera": per_cam,
        "pred_file": str(pred_dir / f"{tag}.npz"),
        "history": hist, "swad_history": swad_hist, "averaging": averaging,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }


if __name__ == "__main__":
    train_cli(run_fold, trainer="pilots.swad", checkpoints=False)
