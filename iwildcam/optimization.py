import math

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .data import ImageDataset

AMP_DTYPE = torch.bfloat16


def param_groups(model: nn.Module, cfg: dict):
    """AdamW parameter groups. With neither key set, all parameters in one group, as before.

    `head_lr_mult` gives the head `lr * head_lr_mult` (a fresh head next to a backbone
    tuned at a small lr). `wd_skip_1d` exempts biases, norms, layer scales and the
    position / class / register tokens from weight decay, the usual ViT fine-tuning set-up.
    """
    mult, skip = cfg.get("head_lr_mult", 1.0), cfg.get("wd_skip_1d", False)
    if mult == 1.0 and not skip:
        return model.parameters()
    wd = cfg.get("weight_decay", 1e-4)
    head = {id(p) for p in model.head.parameters()}
    groups = {}
    for name, p in model.named_parameters():
        is_head = id(p) in head
        no_wd = skip and (p.ndim <= 1 or name.endswith(("pos_embed", "cls_token", "reg_token")))
        groups.setdefault((is_head, no_wd), {
            "params": [], "lr": cfg["lr"] * (mult if is_head else 1.0),
            "weight_decay": 0.0 if no_wd else wd})["params"].append(p)
    return list(groups.values())


def lr_schedule(opt, cfg: dict, total_steps: int):
    """Per-step LR schedule: `warmup_steps` of linear warmup, then constant or, with
    `lr_schedule: cosine`, cosine decay to zero. None (constant LR, as before) if neither
    is set."""
    warmup, cosine = cfg.get("warmup_steps", 0), cfg.get("lr_schedule") == "cosine"
    if not warmup and not cosine:
        return None

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if not cosine:
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def linear_probe_head(model: nn.Module, task, fold, transform, cfg: dict, device: str,
                      amp: bool) -> dict:
    """The LP stage of LP-FT (Kumar et al., ICLR 2022): fit the head on frozen features.

    Fine-tuning from a random head distorts the pretrained features, which costs OOD
    accuracy; starting from a fitted head avoids most of it. Done as the reference code
    (github.com/AnanyaKumar/transfer_learning, unlabeled_extrapolation/log_reg_sk.py):
    features from the model in eval mode without augmentation, standardised by one scalar
    mean and std, sklearn LogisticRegression warm-started along a sweep of C, the best C on
    val (here by macro-F1, our metric), weights mapped back to the raw features.

    Returns:
        The chosen C and the probe's val macro-F1(present).
    """
    from sklearn.linear_model import LogisticRegression
    model.eval()
    feats = {}
    for split in ("train", "val"):
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=AMP_DTYPE, enabled=amp):
            for xb, _, _ in DataLoader(ImageDataset(task, fold[split], transform), batch_size=256,
                                       num_workers=cfg.get("num_workers", 8)):
                out.append(model.features(xb.to(device)).float().cpu())
        feats[split] = torch.cat(out).numpy()
    mu, sd = feats["train"].mean(), feats["train"].std()
    y = {s: task.y[fold[s]] for s in feats}
    clf = LogisticRegression(random_state=cfg["seed"], warm_start=True, max_iter=200)
    best = None
    for c in np.logspace(-4, 1, 6):
        clf.C = c
        clf.fit((feats["train"] - mu) / sd, y["train"])
        pred = clf.predict((feats["val"] - mu) / sd)
        f1 = f1_score(y["val"], pred, average="macro", labels=np.unique(y["val"]))
        if best is None or f1 > best[0]:
            best = (f1, c, clf.coef_.copy(), clf.intercept_.copy())
    f1, c, w, b = best
    assert len(clf.classes_) == task.n_classes, "every class must be in the train split"
    with torch.no_grad():
        model.head.weight.copy_(torch.as_tensor(w / sd))
        model.head.bias.copy_(torch.as_tensor(b - w.sum(1) * mu / sd))
    print(f"linear probe: C={c:.0e}  val macroF1(present) {f1:.3f}", flush=True)
    return {"lp_C": float(c), "lp_val_macro_f1_present": float(f1)}
