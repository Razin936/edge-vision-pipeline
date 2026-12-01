"""Inference latency of the YOLO26n CARLA model per device (CPU, GPU, NPU) and precision (FP32, FP16, INT8).

Pure inference time for one 800 x 800 image (letterboxed real test frame), OpenVINO LATENCY hint,
20 warm-up runs, then 200 timed runs: median, p90, p99. Compile time = preparing the model for the device.
PyTorch on the CPU is timed the same way as the baseline. Plug the laptop in and close heavy programs first.

Run after ml/export_openvino.py:  python ml/bench_openvino.py
Output: docs/openvino_latency.csv
"""

import csv
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "ml" / "weights"
TEST_IMAGES = REPO_ROOT / "data" / "yolo" / "images" / "test"
CACHE_DIR = WEIGHTS_DIR / "ov_cache"
OUT_CSV = REPO_ROOT / "docs" / "openvino_latency.csv"
PRECISIONS = ["fp32", "fp16", "int8"]
WARMUP, RUNS = 20, 200


def letterbox_input(path, size=800):
    """Same preprocessing as YOLO: keep aspect ratio, pad with grey (114) to size x size, RGB, 0..1, NCHW."""
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def timed(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(float(np.median(times)), 2), "p90_ms": round(float(np.percentile(times, 90)), 2),
            "p99_ms": round(float(np.percentile(times, 99)), 2)}


def main():
    blob = letterbox_input(sorted(TEST_IMAGES.glob("*.*"))[0])
    rows = []

    net = YOLO(str(WEIGHTS_DIR / "yolo26n_carla_v2.pt")).model.fuse().eval()
    x = torch.from_numpy(blob)
    with torch.no_grad():
        r = timed(lambda: net(x))
    rows.append({"runtime": "PyTorch", "device": "CPU", "precision": "fp32", "compile_s": 0.0, **r})
    print(f"==> PyTorch      CPU  fp32  median {r['median_ms']:6.2f} ms  p90 {r['p90_ms']:6.2f}  p99 {r['p99_ms']:6.2f}",
          flush=True)

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(CACHE_DIR)})   # compiled models are cached: faster start next time
    for device in core.available_devices:
        for precision in PRECISIONS:
            xml = WEIGHTS_DIR / f"{precision}_openvino_model" / "yolo26n_carla_v2.xml"
            try:
                t0 = time.perf_counter()
                compiled = core.compile_model(str(xml), device, {"PERFORMANCE_HINT": "LATENCY"})
                compile_s = time.perf_counter() - t0
                request = compiled.create_infer_request()
                r = timed(lambda: request.infer({0: blob}))
            except Exception as error:   # a device may not support a model or precision
                print(f"==> OpenVINO     {device:<4} {precision}  failed: {str(error).splitlines()[0][:120]}")
                continue
            rows.append({"runtime": "OpenVINO", "device": device, "precision": precision,
                         "compile_s": round(compile_s, 2), **r})
            print(f"==> OpenVINO     {device:<4} {precision}  median {r['median_ms']:6.2f} ms  p90 {r['p90_ms']:6.2f}  "
                  f"p99 {r['p99_ms']:6.2f}  (compile {compile_s:.1f} s)", flush=True)

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()