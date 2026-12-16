"""Teacher training for the edge classifier."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from ..cli import train_cli
from ..data import (
    BackgroundSwapDataset,
    build_transform,
    class_texts,
    crop_task,
    image_dir_for,
    load_fold,
    load_task,
    make_loaders,
)
from ..models import build_model
from ..optimization import AMP_DTYPE, linear_probe_head, lr_schedule, param_groups
from ..train_utils import (
    PRED_DIR,
    config_key,
    fmt_secs,
    group_name,
    per_camera_scores,
    progress,
    run_key,
    run_name,
    set_seed,
    wandb_run,
)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str, n_classes: int,
             amp: bool = True, desc: str | None = None) -> dict:
    """Run the model over `loader` and score its predictions.

    Args:
        model: the model to evaluate. Put in eval mode and left there.
        loader: yields `(x, y, domain)`; the domain is not used here.
        device: device to run on, e.g. `"cuda"`.
        n_classes: number of species, so absent classes still appear in the report.
        amp: use bfloat16 autocast.
        desc: label for a progress bar over the batches. None means no bar.

    Returns:
        Dict with `accuracy`, `macro_f1`, `macro_f1_present`, and the `pred` and `true`
        arrays.
    """
    model.eval()
    preds, trues = [], []
    for xb, yb, _domain in progress(loader, desc):
        xb = xb.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=amp):
            logits = model(xb)
        preds.append(logits.float().argmax(1).cpu().numpy())
        trues.append(yb.numpy())
    p, t = np.concatenate(preds), np.concatenate(trues)
    labels = list(range(n_classes))
    present = [c for c in labels if (t == c).any()]
    return {
        "macro_f1": float(f1_score(t, p, average="macro", labels=labels, zero_division=0)),
        "macro_f1_present": float(f1_score(t, p, average="macro", labels=present,
                                           zero_division=0)),
        "accuracy": float(accuracy_score(t, p)),
        "n_classes_present": len(present),
        "per_class_f1": [float(v) for v in
                         f1_score(t, p, average=None, labels=labels, zero_division=0)],
        "support": [int((t == c).sum()) for c in labels],
        "n": int(len(t)),
        "_pred": p, "_true": t,
    }


def run_fold(cfg: dict) -> dict:
    """Train one model on one fold and score it on the test split.

    Trains for `cfg["epochs"]`, keeping the weights that scored best on validation, then
    evaluates those on the test split. This is the loop to edit when adding a method: the
    training batches are `(x, y, domain)`, so an adaptation term needs no changes
    elsewhere.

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
    if cfg.get("crops"):
        task = crop_task(task, cfg["split"], cfg["crops"])
    fold = load_fold(task, cfg["split"])

    model_kwargs = dict(cfg.get("model_kwargs", {}))
    if model_kwargs.get("zeroshot_head"):
        model_kwargs["classnames"] = class_texts(task.classes,
                                                 model_kwargs.pop("text_type", "common"))
    model = build_model(cfg["model"], task.n_classes,
                        pretrained=cfg.get("pretrained", True), **model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if cfg.get("grad_checkpointing"):
        model.backbone.set_grad_checkpointing(True)

    size = cfg.get("size", 448)
    train_tf = build_transform(size, True, model.mean, model.std, cfg.get("randaugment"),
                               cfg.get("grayscale", 0.0))
    train_ds = None
    if cfg.get("bg_swap"):
        bs = cfg["bg_swap"]
        held = task.empty[cfg["split"]] != "train"
        empty = task.empty[held if bs["cameras"] == "target" else ~held]
        train_ds = BackgroundSwapDataset(task, fold["train"], train_tf, empty, bs.get("p", 0.5),
                                         bs.get("masks"))
    loaders = make_loaders(task, fold, cfg["batch_size"], size, cfg.get("num_workers", 8),
                           train_tf, build_transform(size, False, model.mean, model.std),
                           train_ds)
    print(f"{task.summary()}\nfold {cfg['split']}: "
          + "  ".join(f"{k}={len(v):,}" for k, v in fold.items()), flush=True)
    log = wandb_run(cfg)

    lp, init_head = {}, None
    if cfg.get("lp_init"):
        lp = linear_probe_head(model, task, fold, build_transform(size, False, model.mean,
                                                                  model.std), cfg, device, amp)
        init_head = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}

    opt = torch.optim.AdamW(param_groups(model, cfg), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 1e-4))
    sched = lr_schedule(opt, cfg, cfg["epochs"] * len(loaders["train"]))
    beta = cfg.get("cb_beta")
    if beta is not None:
        train_y = task.y[fold["train"]]
        class_counts = np.bincount(train_y, minlength=task.n_classes)
        effective_num = 1.0 - np.power(beta, class_counts)
        effective_num = np.where(effective_num == 0, 1.0, effective_num)
        weights = (1.0 - beta) / effective_num
        weights = weights / np.sum(weights) * task.n_classes
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
        crit = nn.CrossEntropyLoss(
            weight=class_weights_tensor,
            label_smoothing=cfg.get("label_smoothing", 0.0),
        )
    else:
        crit = nn.CrossEntropyLoss(
            label_smoothing=cfg.get("label_smoothing", 0.0),
        )

    best, best_state = {"macro_f1_present": -1.0}, None
    hist = []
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
            if cfg.get("grad_clip"):
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            if sched is not None:
                sched.step()
            total += loss.item() * len(yb)
            seen += len(yb)
            bar.set_postfix_str(f"loss {total / seen:.3f}", refresh=False)

        val = evaluate(model, loaders["val"], device, task.n_classes, amp,
                       desc="val" if verbose else None)
        hist.append({"epoch": epoch, "loss": total / max(seen, 1),
                     "val_macro_f1_present": val["macro_f1_present"],
                     "seconds": round(time.time() - epoch_started, 1)})
        log.log({**hist[-1], "lr": cfg["lr"],
                 "val_accuracy": val["accuracy"]}, step=epoch)
        if val["macro_f1_present"] > best["macro_f1_present"]:
            best = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"  epoch {epoch:2d}  loss {hist[-1]['loss']:.3f}  "
                  f"val macroF1(present) {val['macro_f1_present']:.3f}  "
                  f"{fmt_secs(hist[-1]['seconds'])}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    if cfg.get("ckpt_dir"):
        ckpt_path = Path(cfg["ckpt_dir"]) / f"{run_name(cfg)}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "run_key": run_key(cfg),
                    "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                    "val_macro_f1_present": best["macro_f1_present"],
                    **({"init_head": init_head} if init_head is not None else {})}, ckpt_path)
        print(f"checkpoint: {ckpt_path}", flush=True)
    test = evaluate(model, loaders["test"], device, task.n_classes, amp,
                    desc="test" if verbose else None)

    test_cam = task.camera[fold["test"]]
    per_cam = per_camera_scores(test["_pred"], test["_true"], test_cam)

    pred_dir = Path(cfg.get("pred_dir", PRED_DIR))
    pred_dir.mkdir(parents=True, exist_ok=True)
    tag = (f"{cfg['split']}_{cfg['model']}_s{cfg['seed']}_sz{cfg.get('size', 448)}"
           f"_{'pre' if cfg.get('pretrained', True) else 'scratch'}_e{cfg['epochs']}_{run_key(cfg)[:8]}")
    np.savez_compressed(pred_dir / f"{tag}.npz", pred=test["_pred"], true=test["_true"],
                        camera=test_cam, index=fold["test"])

    log.log({"test_macro_f1_present": test["macro_f1_present"],
             "test_macro_f1": test["macro_f1"], "test_accuracy": test["accuracy"],
             "val_macro_f1_present_best": best["macro_f1_present"],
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
        "val_macro_f1_present": best["macro_f1_present"],
        "test_macro_f1": test["macro_f1"],
        "test_macro_f1_present": test["macro_f1_present"],
        "test_accuracy": test["accuracy"],
        "test_n_classes_present": test["n_classes_present"],
        "test_per_class_f1": test["per_class_f1"], "test_support": test["support"],
        "test_per_camera": per_cam,
        "pred_file": str(pred_dir / f"{tag}.npz"),
        "history": hist,
        **lp,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }


if __name__ == "__main__":
    train_cli(run_fold, trainer="edge.train")
