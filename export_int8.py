import argparse, os, time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import timm
import torch


def benchmark_onnx(path: str, size: int, n_runs: int = 200) -> float:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # Strictly 1 CPU core (edge device simulation)
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, size, size).astype(np.float32)

    for _ in range(20):  # Warmup
        sess.run(None, {"input": x})

    t0 = time.perf_counter()
    for _ in range(n_runs):
        sess.run(None, {"input": x})
    return (time.perf_counter() - t0) / n_runs * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-prefix", default="checkpoints/model_b")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = timm.create_model(ckpt["student_model"], pretrained=False, num_classes=ckpt["n_classes"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    size = ckpt["size"]
    fp32_path = f"{args.out_prefix}_fp32.onnx"
    int8_path = f"{args.out_prefix}_int8.onnx"

    # 1. Export FP32 ONNX
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model, dummy, fp32_path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    # 2. Quantize to INT8
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)

    # 3. Benchmark both
    for label, p in [("FP32", fp32_path), ("INT8", int8_path)]:
        mb = os.path.getsize(p) / (1024 * 1024)
        ms = benchmark_onnx(p, size)
        print(f"{label:4s} | Size: {mb:5.2f} MB | 1-CPU-Core Latency: {ms:5.2f} ms/img")


if __name__ == "__main__":
    main()