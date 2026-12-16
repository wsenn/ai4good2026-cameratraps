import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from iwildcam.data import load_fold, load_task

from .common import Photos, baseline, detected


def box_mask(boxes, n=224):
    m = np.zeros((n, n), dtype=np.float32)
    for x, y, w, h in boxes:
        x0, y0 = int(np.floor(x * n)), int(np.floor(y * n))
        x1, y1 = int(np.ceil((x + w) * n)), int(np.ceil((y + h) * n))
        m[max(0, y0):min(n, y1), max(0, x0):min(n, x1)] = 1
    return m


def gradcam(model, images):
    acts = {}

    def capture(module, inputs, output):
        acts["layer4"] = output

    with model.backbone.layer4.register_forward_hook(capture):
        logits = model(images)
    a = acts["layer4"]
    pred = logits.argmax(1)
    target = logits.gather(1, pred[:, None]).sum()
    grad, = torch.autograd.grad(target, a)
    weights = grad.mean((2, 3), keepdim=True)
    cam = F.relu((weights * a).sum(1)).detach()
    up = F.interpolate(cam[:, None], size=(224, 224), mode="bilinear", align_corners=False)
    return pred.cpu(), up[:, 0].clamp(min=0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Measure predicted-class Grad-CAM inside animal boxes.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="official_ood baseline, seed 0")
    args = parser.parse_args()

    task = load_task(require_files=False)
    rows = detected(task.df.iloc[load_fold(task, "official_ood")["val"]])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = baseline(args.checkpoint, task.n_classes, "official_ood", 0).to(device)
    loader = DataLoader(Photos(rows, "full"), batch_size=64)
    shares, correct = [], []
    for images, labels, indices in loader:
        pred, maps = gradcam(model, images.to(device))
        correct.extend((pred == labels).tolist())
        for heat, i in zip(maps, indices.tolist()):
            mask = box_mask(rows.boxes.iat[i])
            total = heat.sum()
            shares.append(float((heat * mask).sum() / total) if total > 0 else np.nan)
    results = pd.DataFrame({"correct": correct, "share_in_box": shares})
    print(f"official_ood validation frames with boxes {len(rows)}, zero heat {results.share_in_box.isna().sum()}")
    means = results.groupby("correct").share_in_box.mean()
    for outcome, value in means.items():
        label = "correct" if outcome else "wrong"
        print(f"{label} mean share inside boxes {value:.4f}")


if __name__ == "__main__":
    main()
