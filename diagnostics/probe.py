import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from iwildcam.data import load_fold, load_task
from iwildcam.models import build_model

from .common import Photos, detected


def probe_frames(task):
    rows = task.df.iloc[load_fold(task, "official_ood")["val"]]
    model = rows.camera_model.str.upper()
    selected = (
        model.str.fullmatch(r"CAM\d+", na=False)
        | model.str.contains("HC500|RM45", na=False)
        | rows.camera_make.str.lower().str.startswith("panthera", na=False)
    )
    return rows[selected]


def within_camera_split(cam, burst, rng):
    tr = np.zeros(len(cam), bool)
    keep = np.zeros(len(cam), bool)
    for c in np.unique(cam):
        bs = np.unique(burst[cam == c])
        if len(bs) < 2:
            continue
        rng.shuffle(bs)
        half = set(bs[: len(bs) // 2])
        idx = np.flatnonzero(cam == c)
        keep[idx] = True
        tr[idx] = [b in half for b in burst[idx]]
    return tr, keep


def probe(features, cam, tr, keep):
    fit, score = keep & tr, keep & ~tr
    scaler = StandardScaler().fit(features[fit])
    classifier = LogisticRegression(max_iter=3000, C=0.1)
    classifier.fit(scaler.transform(features[fit]), cam[fit])
    pred = classifier.predict(scaler.transform(features[score]))
    return balanced_accuracy_score(cam[score], pred)


@torch.no_grad()
def main():
    task = load_task(require_files=False)
    frames = probe_frames(task)
    rows = detected(frames)
    cam = rows.location.to_numpy()
    burst = rows.burst_id.to_numpy()
    print(f"Selected {len(frames)} frames, {len(rows)} with boxes from {rows.location.nunique()} cameras")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model("resnet18", task.n_classes, pretrained=True).to(device).eval()
    for variant in ("background", "animal"):
        loader = DataLoader(Photos(rows, variant), batch_size=128)
        features = torch.cat([model.features(x.to(device)).cpu() for x, _, _ in loader]).numpy()
        scores = []
        for seed in range(1, 6):
            split = within_camera_split(cam, burst, np.random.default_rng(seed))
            scores.append(probe(features, cam, *split))
            print(f"{variant} split seed {seed} balanced accuracy {scores[-1]:.4%}")
        print(f"{variant} mean balanced accuracy {np.mean(scores):.1%}")


if __name__ == "__main__":
    main()
