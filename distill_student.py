import argparse, time
from pathlib import Path
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from iwildcam.data import build_transform, crop_task, image_dir_for, load_fold, load_task, make_loaders
from iwildcam.models import build_model
from iwildcam.train import evaluate, AMP_DTYPE
from iwildcam.train_utils import set_seed


def cb_weights(train_y: np.ndarray, n_classes: int, beta: float, device: str) -> torch.Tensor:
    counts = np.bincount(train_y, minlength=n_classes)
    eff = 1.0 - np.power(beta, counts)
    eff = np.where(eff == 0, 1.0, eff)
    w = (1.0 - beta) / eff
    w = w / np.sum(w) * n_classes
    return torch.tensor(w, dtype=torch.float32, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", required=True, help="Path to saved teacher .pt checkpoint")
    ap.add_argument("--teacher-model", default="resnet50")
    ap.add_argument("--student-model", default="tf_efficientnet_lite0", help="e.g. tf_efficientnet_lite0 or mobilenetv3_small_100")
    ap.add_argument("--split", default="official_ood", choices=["official_ood", "random_burst"])
    ap.add_argument("--crops", default="crops_s224_conf02")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--alpha", type=float, default=0.7, help="Weight on teacher soft targets")
    ap.add_argument("--temp", type=float, default=3.0, help="Distillation temperature")
    ap.add_argument("--cb-beta", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="checkpoints/model_b_student.pt")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load cropped dataset
    task = load_task(10, 5, image_dir=image_dir_for(args.size), require_files=True)
    task = crop_task(task, args.split, args.crops)
    fold = load_fold(task, args.split)

    # 2. Load frozen teacher (using the exact model_kwargs saved in the checkpoint)
    ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
    teacher_kwargs = dict(ckpt.get("config", {}).get("model_kwargs", {}))
    teacher_kwargs.pop("zeroshot_head", None)
    teacher_kwargs.pop("text_type", None)
    teacher = build_model(args.teacher_model, task.n_classes, pretrained=False, **teacher_kwargs).to(device)
    teacher.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    # 3. Build fast student
    student = timm.create_model(args.student_model, pretrained=True, num_classes=task.n_classes).to(device)
    mean, std = student.default_cfg["mean"], student.default_cfg["std"]

    train_tf = build_transform(args.size, True, mean, std, randaugment=[2, 9], grayscale=0.0)
    eval_tf = build_transform(args.size, False, mean, std)
    loaders = make_loaders(task, fold, args.batch_size, args.size, 8, train_tf, eval_tf)

    # 4. Losses & optimizer
    ce_crit = nn.CrossEntropyLoss(weight=cb_weights(task.y[fold["train"]], task.n_classes, args.cb_beta, device))
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loaders["train"]))

    best_f1, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        student.train()
        t0 = time.time()
        for xb, yb, _ in loaders["train"]:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=AMP_DTYPE, enabled=(device == "cuda")):
                t_logits = teacher(xb)
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=(device == "cuda")):
                s_logits = student(xb)
                loss_ce = ce_crit(s_logits, yb)
                loss_kd = F.kl_div(
                    F.log_softmax(s_logits / args.temp, dim=1),
                    F.softmax(t_logits / args.temp, dim=1),
                    reduction="batchmean",
                ) * (args.temp ** 2)
                loss = (1.0 - args.alpha) * loss_ce + args.alpha * loss_kd

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        val = evaluate(student, loaders["val"], device, task.n_classes, amp=(device == "cuda"))
        print(f"Epoch {epoch:2d}/{args.epochs} | val macroF1: {val['macro_f1_present']:.4f} | {time.time()-t0:.1f}s")
        if val["macro_f1_present"] > best_f1:
            best_f1 = val["macro_f1_present"]
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    # 5. Evaluate best student on test & save
    student.load_state_dict(best_state)
    test = evaluate(student, loaders["test"], device, task.n_classes, amp=(device == "cuda"))
    print(f"\n[{args.split}] Test macroF1(present): {test['macro_f1_present']:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "student_model": args.student_model,
                "n_classes": task.n_classes, "size": args.size, "mean": mean, "std": std}, args.out)
    print(f"Saved student to {args.out}")


if __name__ == "__main__":
    main()