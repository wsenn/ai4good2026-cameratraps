import argparse
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

from iwildcam.data import image_dir_for, load_fold, load_task


class RealTimeCameraTrapPipeline:
    def __init__(
        self,
        onnx_path: str,
        class_names: list[str],
        det_thresh: float = 0.25,
        max_frames: int = 2,
        exit_conf: float = 1.0,
        size: int = 224,
    ):
        from PytorchWildlife.models import detection as pw_detection

        self.detector = pw_detection.MegaDetectorV6(
            device="cpu", pretrained=True, version="MDV6-yolov10-c"
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.classifier = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.class_names = class_names
        self.det_thresh = det_thresh
        self.max_frames = max_frames
        self.exit_conf = exit_conf
        self.size = size

    def _preprocess(self, crop: Image.Image) -> np.ndarray:
        img = crop.resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        return arr.transpose(2, 0, 1)[None, ...]

    def classify_burst(self, image_paths: list[str]) -> dict:
        """Process a raw burst on CPU: detect & crop animals, skip blanks, stop at max_frames or exit_conf."""
        t0 = time.perf_counter()
        prob_sum = np.zeros(len(self.class_names), dtype=np.float64)
        n_classified = 0
        det_ms, cls_ms = 0.0, 0.0

        for path in image_paths:
            td = time.perf_counter()
            det = self.detector.single_image_detection(path)
            det_ms += (time.perf_counter() - td) * 1000.0

            boxes = [
                b
                for b, c, s in zip(
                    det["detections"].xyxy, det["detections"].class_id, det["detections"].confidence
                )
                if c == 0 and s >= self.det_thresh
            ]
            if not boxes:
                continue

            img = Image.open(path).convert("RGB")
            x1, y1, x2, y2 = map(int, boxes[0])
            crop = img.crop((x1, y1, x2, y2))

            tc = time.perf_counter()
            logits = self.classifier.run(None, {"input": self._preprocess(crop)})[0][0]
            cls_ms += (time.perf_counter() - tc) * 1000.0

            e = np.exp(logits - logits.max())
            probs = e / e.sum()
            prob_sum += probs
            n_classified += 1

            if n_classified >= self.max_frames or (prob_sum / n_classified).max() >= self.exit_conf:
                break

        total_ms = (time.perf_counter() - t0) * 1000.0
        if n_classified == 0:
            return {
                "species": "empty",
                "confidence": 1.0,
                "frames_used": 0,
                "det_ms": det_ms,
                "cls_ms": cls_ms,
                "total_ms": total_ms,
            }

        final_probs = prob_sum / n_classified
        top_idx = int(final_probs.argmax())
        conf = float(final_probs[top_idx])
        return {
            "species": self.class_names[top_idx],
            "confidence": conf,
            "needs_human_review": conf < 0.70,
            "frames_used": n_classified,
            "det_ms": det_ms,
            "cls_ms": cls_ms,
            "total_ms": total_ms,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument(
        "--n-bursts", type=int, default=20, help="Number of unseen-camera sequences to benchmark"
    )
    ap.add_argument("--max-frames", type=int, default=2)
    ap.add_argument(
        "--exit-conf", type=float, default=1.0, help="Set e.g. 0.85 for early-exit, 1.0 for fixed k"
    )
    args = ap.parse_args()

    print("Historical scoring: ImageNet normalization, seq_id, detected frames only")
    task = load_task(10, 5, image_dir=image_dir_for(448), require_files=True)
    fold = load_fold(task, "official_ood")
    test_df = task.df.iloc[fold["test"]].reset_index(drop=True)
    burst_col = "seq_id"
    class_names = [str(c) for c in range(task.n_classes)]

    pipe = RealTimeCameraTrapPipeline(
        onnx_path=args.onnx,
        class_names=class_names,
        max_frames=args.max_frames,
        exit_conf=args.exit_conf,
    )

    burst_ids = test_df[burst_col].unique()[: args.n_bursts]
    det_times, cls_times, tot_times, frames_used = [], [], [], []

    print(
        f"Benchmarking {len(burst_ids)} unseen-camera sequences on CPU (max_frames={args.max_frames})...\n"
    )
    for b in burst_ids:
        sub = test_df[test_df[burst_col] == b]
        col = next(
            (c for c in ("file_name", "filename", "path", "image_path", "image_id") if c in sub.columns),
            None,
        )
        paths = [
            str(p)
            if str(p).startswith("/")
            else str(task.image_dir / (p if str(p).endswith(".jpg") else f"{p}.jpg"))
            for p in sub[col].tolist()
        ]
        res = pipe.classify_burst(paths)
        det_times.append(res["det_ms"])
        cls_times.append(res["cls_ms"])
        tot_times.append(res["total_ms"])
        frames_used.append(res["frames_used"])
        print(
            f"Sequence {str(b):12s} | frames={res['frames_used']} | det={res['det_ms']:6.1f}ms | "
            f"cls={res['cls_ms']:5.1f}ms | total={res['total_ms']:6.1f}ms | pred={res['species']} ({res['confidence']:.2f})"
        )

    print("\n=== End-to-End CPU Benchmark Summary ===")
    print(f"  Avg Frames Classified / Sequence : {np.mean(frames_used):.2f}")
    print(f"  Avg Detector Time (MDv6)      : {np.mean(det_times):.1f} ms/sequence")
    print(f"  Avg Classifier Time (ONNX)    : {np.mean(cls_times):.1f} ms/sequence")
    print(f"  Avg Total End-to-End Latency  : {np.mean(tot_times):.1f} ms/sequence")


if __name__ == "__main__":
    main()
