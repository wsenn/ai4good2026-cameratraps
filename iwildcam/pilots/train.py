"""Training with sample weights, visit sampling, camera folds or animal focus."""

from __future__ import annotations

import os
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
    RESULTS,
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
from .experiments import (
    ExperimentDataset,
    FocusLoss,
    any_option,
    apply_train_weights,
    cv5_fold,
    focus_boxes,
    focus_val_summary,
    image_and_burst_scores,
    save_val_outputs,
    train_sampler,
)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str, n_classes: int,
             amp: bool = True, desc: str | None = None, focus: FocusLoss | None = None) -> dict:
    """Run the model over `loader` and score its predictions.

    Args:
        model: the model to evaluate. Put in eval mode and left there.
        loader: yields `(x, y, domain)`; the domain is not used here. With `focus`, it may
            also yield the box mask (option 5).
        device: device to run on, e.g. `"cuda"`.
        n_classes: number of species, so absent classes still appear in the report.
        amp: use bfloat16 autocast.
        desc: label for a progress bar over the batches. None means no bar.
        focus: option 5. With box masks in the batches, also returns `_focus_share`, the
            CAM share inside the box per photo (NaN without a box).

    Returns:
        Dict with `accuracy`, `macro_f1`, `macro_f1_present`, and the `pred`, `true` and
        `prob` (class probabilities) arrays.
    """
    model.eval()
    preds, trues, shares, probs = [], [], [], []
    for xb, yb, _domain, *extra in progress(loader, desc):
        xb = xb.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=amp):
            logits = model(xb)
        if focus is not None and extra:
            inside, _out, has = focus.shares(model.head.weight, yb.to(device),
                                             extra[-1].to(device))
            shares.append(torch.where(has, inside, torch.nan).cpu().numpy())
        preds.append(logits.float().argmax(1).cpu().numpy())
        probs.append(logits.float().softmax(1).cpu().numpy())
        trues.append(yb.numpy())
    p, t = np.concatenate(preds), np.concatenate(trues)
    share = {"_focus_share": np.concatenate(shares)} if shares else {}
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
        "_pred": p, "_true": t, "_prob": np.concatenate(probs), **share,
    }


def train_loss(model: nn.Module, xb, yb, extra: list, crit, crit_each, weighted: bool,
               focus: FocusLoss | None = None):
    """The loss of one train batch, and its cross-entropy part.

    Args:
        extra: what the batch holds after `(x, y, domain)`, on the device: the loss
            weights when `weighted` (option 1), then the box masks with `focus` (option 5).
        crit, crit_each: cross-entropy, mean and per photo.

    Returns:
        `(loss, ce)`: the cross-entropy, weighted when `weighted`, plus with `focus`
        `focus.lam` times the focus term.
    """
    logits = model(xb)
    if weighted:
        w = extra[0].float()
        ce = (crit_each(logits, yb) * w).sum() / w.sum()
    else:
        ce = crit(logits, yb)
    if focus is None:
        return ce, ce
    return ce + focus.lam * focus(model.head.weight, yb, extra[-1]), ce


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
    if cfg["split"] == "cv5":
        fold = cv5_fold(task, cfg["cv_fold"])
    else:
        fold = load_fold(task, cfg["split"])
    train_w = None
    if cfg.get("train_weights") is not None:
        fold["train"], train_w = apply_train_weights(task, fold["train"], cfg["train_weights"])

    model_kwargs = dict(cfg.get("model_kwargs", {}))
    if model_kwargs.get("zeroshot_head"):
        model_kwargs["classnames"] = class_texts(task.classes,
                                                 model_kwargs.pop("text_type", "common"))
    model = build_model(cfg["model"], task.n_classes,
                        pretrained=cfg.get("pretrained", True), **model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if cfg.get("grad_checkpointing"):
        model.backbone.set_grad_checkpointing(True)
    focus, boxes = None, None
    if cfg.get("focus_lambda") is not None:
        if cfg.get("crops") or cfg.get("bg_swap") or cfg.get("randaugment"):
            raise ValueError("focus_lambda needs full photos, and no RandAugment (v2 "
                             "RandAugment does not move a mask)")
        focus = FocusLoss(model, cfg["focus_lambda"])
        boxes = focus_boxes(task, cfg.get("focus_conf", 0.6))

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
    if train_w is not None or cfg.get("fda_beta") is not None or focus is not None:
        if train_ds is not None:
            raise ValueError("train_weights / fda_beta do not combine with bg_swap")
        train_ds = ExperimentDataset(task, fold["train"], train_tf, train_w, cfg.get("fda_beta"),
                                     cfg.get("fda_p", 0.5), size,
                                     None if focus is None else boxes[fold["train"]])
    eval_tf = build_transform(size, False, model.mean, model.std)
    val_ds = None if focus is None else ExperimentDataset(task, fold["val"], eval_tf,
                                                          boxes=boxes[fold["val"]])
    loaders = make_loaders(task, fold, cfg["batch_size"], size, cfg.get("num_workers", 8),
                           train_tf, eval_tf, train_ds,
                           train_sampler(cfg, task, fold["train"]), val_ds)
    print(f"{task.summary()}\nfold {cfg['split']}: "
          + "  ".join(f"{k}={len(v):,}" for k, v in fold.items()), flush=True)
    log = wandb_run(cfg)
    by_burst = task.df[task.burst_col].to_numpy() if cfg.get("wandb") else None

    lp, init_head = {}, None
    if cfg.get("lp_init"):
        lp = linear_probe_head(model, task, fold, build_transform(size, False, model.mean,
                                                                  model.std), cfg, device, amp)
        init_head = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}

    opt = torch.optim.AdamW(param_groups(model, cfg), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 1e-4))
    sched = lr_schedule(opt, cfg, cfg["epochs"] * len(loaders["train"]))
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    crit_each = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0),
                                    reduction="none")

    best, best_state, best_named = {"macro_f1_present": -1.0}, None, {}
    hist = []
    verbose = cfg.get("verbose", True)
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_started = time.time()
        model.train()
        total, seen, ce_total = 0.0, 0, 0.0
        bar = progress(loaders["train"],
                       f"epoch {epoch}/{cfg['epochs']}" if verbose else None)
        for xb, yb, domain, *extra in bar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            extra = [e.to(device, non_blocking=True) for e in extra]
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=amp):
                loss, ce = train_loss(model, xb, yb, extra, crit, crit_each,
                                      train_w is not None, focus)
            if focus is not None:
                ce_total += ce.detach().float() * len(yb)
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
                       desc="val" if verbose else None, focus=focus)
        hist.append({"epoch": epoch, "loss": total / max(seen, 1),
                     "val_macro_f1_present": val["macro_f1_present"],
                     "seconds": round(time.time() - epoch_started, 1)})
        if focus is not None:
            hist[-1].update(ce=float(ce_total) / max(seen, 1), **focus.epoch_stats(),
                            **focus_val_summary(val))
        named = ({} if by_burst is None
                 else image_and_burst_scores("val", val, by_burst[fold["val"]]))
        log.log({**hist[-1], "lr": cfg["lr"],
                 "val_accuracy": val["accuracy"], **named}, step=epoch)
        if val["macro_f1_present"] > best["macro_f1_present"]:
            best, best_named = val, named
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            h = hist[-1]
            parts = (f"  ce {h['ce']:.3f}  focus {h['focus_loss']:.3f}  share in box "
                     f"{h['focus_share']:.3f}  val share {h.get('val_focus_share', np.nan):.3f}"
                     if focus is not None else "")
            print(f"  epoch {epoch:2d}  loss {h['loss']:.3f}{parts}  "
                  f"val macroF1(present) {val['macro_f1_present']:.3f}  "
                  f"{fmt_secs(h['seconds'])}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    if cfg.get("save_val_outputs"):
        out_dir = Path(os.path.expanduser(str(cfg.get("val_output_dir")
                                              or RESULTS / "val_outputs")))
        save_val_outputs(model, loaders["val"], task, fold["val"], device, amp,
                         out_dir / f"{run_name(cfg)}.npz", AMP_DTYPE)
    if cfg.get("ckpt_dir"):
        ckpt_path = Path(cfg["ckpt_dir"]) / f"{run_name(cfg)}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "run_key": run_key(cfg),
                    "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                    "val_macro_f1_present": best["macro_f1_present"],
                    **({"init_head": init_head} if init_head is not None else {})}, ckpt_path)
        print(f"checkpoint: {ckpt_path}", flush=True)
    if len(fold["test"]):
        test = evaluate(model, loaders["test"], device, task.n_classes, amp,
                        desc="test" if verbose else None)

        test_cam = task.camera[fold["test"]]
        per_cam = per_camera_scores(test["_pred"], test["_true"], test_cam)

        pred_dir = Path(cfg.get("pred_dir", PRED_DIR))
        pred_dir.mkdir(parents=True, exist_ok=True)
        tag = (f"{cfg['split']}_{cfg['model']}_s{cfg['seed']}_sz{cfg.get('size', 448)}"
               f"_{'pre' if cfg.get('pretrained', True) else 'scratch'}_e{cfg['epochs']}")
        if any_option(cfg):
            tag += f"_{run_key(cfg)[:8]}"
        pred_file = str(pred_dir / f"{tag}.npz")
        np.savez_compressed(pred_file, pred=test["_pred"], true=test["_true"],
                            camera=test_cam, index=fold["test"])
    else:
        test = dict.fromkeys(("macro_f1", "macro_f1_present", "accuracy", "n_classes_present",
                              "per_class_f1", "support"))
        per_cam, pred_file = None, None

    named = {f"{k}_best": v for k, v in best_named.items()}
    if by_burst is not None and len(fold["test"]):
        named.update(image_and_burst_scores("test", test, by_burst[fold["test"]]))
    log.log({k: v for k, v in {
        "test_macro_f1_present": test["macro_f1_present"],
        "test_macro_f1": test["macro_f1"], "test_accuracy": test["accuracy"],
        "val_macro_f1_present_best": best["macro_f1_present"],
        "seconds": round(time.time() - started, 1), **named}.items() if v is not None})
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
        "pred_file": pred_file,
        "n_steps": cfg["epochs"] * len(loaders["train"]),
        "history": hist,
        **lp,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }


if __name__ == "__main__":
    train_cli(run_fold, trainer="pilots.train", cv=True)
