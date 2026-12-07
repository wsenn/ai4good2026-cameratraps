import argparse
import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from iwildcam.data import ImageDataset, build_transform, crop_task, image_dir_for, load_fold, load_task


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def score_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = np.unique(y_true)
    return float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="Path to model_b_int8.onnx")
    ap.add_argument("--split", default="official_ood", choices=["official_ood", "random_burst"])
    ap.add_argument("--crops", default="crops_s224_conf02")
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    task = load_task(10, 5, image_dir=image_dir_for(args.size), require_files=True)
    task = crop_task(task, args.split, args.crops)
    fold = load_fold(task, args.split)
    test_idx = fold["test"]

    # Run ONNX INT8 inference
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    tf = build_transform(args.size, False, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    loader = DataLoader(ImageDataset(task, test_idx, tf), batch_size=64, num_workers=4)

    probs_list, trues_list = [], []
    for xb, yb, _ in loader:
        logits = sess.run(None, {"input": xb.numpy()})[0]
        probs_list.append(softmax(logits))
        trues_list.append(yb.numpy())

    probs = np.concatenate(probs_list)
    trues = np.concatenate(trues_list)

    # Group test indices by burst ID (check your task.df column name: e.g. 'burst' or 'seq_id')
    burst_col = "burst" if "burst" in task.df.columns else "seq_id"
    bursts = task.df.iloc[test_idx][burst_col].to_numpy()
    unique_bursts = np.unique(bursts)

    print(f"\n=== Fixed Frames per Burst ({args.split}) ===")
    for k in [1, 2, 3, 5, 999]:
        preds = np.zeros_like(trues)
        used_frames = []
        for b in unique_bursts:
            idx = np.where(bursts == b)[0]
            take = idx[:k]
            used_frames.append(len(take))
            preds[idx] = probs[take].mean(axis=0).argmax()
        label = "all" if k == 999 else f"k={k}"
        print(f"  {label:4s} | avg frames/burst: {np.mean(used_frames):4.2f} | Macro-F1: {score_macro_f1(trues, preds):.4f}")

    print(f"\n=== Real-Time Confidence Early-Exit ({args.split}) ===")
    for thresh in [0.75, 0.85, 0.90, 0.95]:
        preds = np.zeros_like(trues)
        used_frames = []
        for b in unique_bursts:
            idx = np.where(bursts == b)[0]
            running_sum = np.zeros(probs.shape[1], dtype=np.float64)
            n_used = 0
            for i in idx:
                running_sum += probs[i]
                n_used += 1
                avg_p = running_sum / n_used
                if avg_p.max() >= thresh:
                    break
            used_frames.append(n_used)
            preds[idx] = (running_sum / n_used).argmax()
        print(f"  conf>={thresh:.2f} | avg frames/burst: {np.mean(used_frames):4.2f} | Macro-F1: {score_macro_f1(trues, preds):.4f}")


if __name__ == "__main__":
    main()