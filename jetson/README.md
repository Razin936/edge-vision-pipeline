# NVIDIA Jetson Nano: TensorRT and CUDA

![Jetson Nano used for this project](../docs/images/jetson_nano_board.jpg)
*The Jetson Nano used here: powered over micro-USB, connected over Ethernet, controlled headless over SSH.*

Same YOLO26n model as in `ml/` and `inference/`, deployed on an NVIDIA Jetson Nano with TensorRT.
The C++ detector (`src/yolo_tensorrt.hpp`) is a port of the OpenVINO detector in `inference/src/`:
identical preprocessing, decoding and NMS, only the inference engine differs.

## Board and software
- Jetson Nano Developer Kit, 4 GB (Maxwell GPU, 128 CUDA cores), power mode MAXN (10 W)
- JetPack 4.6.1 (L4T 32.7.1, Ubuntu 18.04), CUDA 10.2, TensorRT 8.2.1, OpenCV 4.1.1, GCC 7.5, CMake 3.10
- Headless setup: SD card flashed with balenaEtcher, first-boot configuration over the micro-USB
  serial console, then SSH over Ethernet
- 4 GB extra swap file (engine building needs more than the 4 GB RAM)
- Power: a wall charger (5 V, at least 2.5 A) is required; laptop USB power shut the board off under GPU load

## Model conversion
On the laptop (Ultralytics 8.4.223), fixed input 800 x 800, ONNX opset 13 (supported by TensorRT 8.2):

    python -c "from ultralytics import YOLO; YOLO('ml/weights/yolo26n_carla_v2.pt').export(format='onnx', imgsz=800, opset=13, simplify=True)"
    scp ml\weights\yolo26n_carla_v2.onnx <user>@<jetson-ip>:~/edge-vision/models/

On the Jetson (FP16 engine, all layers run on the GPU, one-time build 986 s, engine 10 MB):

    /usr/src/tensorrt/bin/trtexec --onnx=yolo26n_carla_v2.onnx --saveEngine=yolo26n_fp16.engine --fp16 --workspace=1024

## Build and run the C++ benchmark on the Jetson

    git clone https://github.com/Razin936/edge-vision-pipeline.git repo
    cd repo/jetson && mkdir -p build && cd build && cmake .. && make -j4
    ./detect_bench_trt <yolo26n_fp16.engine> <test image folder> 400 cpp_fp16_Jetson.csv

## Results (test town Town02, 400 images, 800 x 600 input, FP16, MAXN)

**Accuracy:** compared box by box with the Python reference (`ml/parity_cpp.py`, `docs/cpp_parity.csv`):

| Result | Boxes | Matched | Mean box shift | Precision | Recall |
|---|---|---|---|---|---|
| Python reference (FP32, CPU) | 1,317 | 100 % | 0 px | 0.728 | 0.503 |
| **Jetson Nano, TensorRT FP16** | 1,319 | 99.6 % | 0.2 px | 0.727 | 0.503 |
| Laptop Arc GPU, OpenVINO (FP16 inside) | 1,324 | 99.8 % | 0.2 px | 0.725 | 0.503 |

The small differences come only from FP16 rounding; recall is unchanged.

**Latency per frame (C++ end to end):**

| Stage | Median | p99 |
|---|---|---|
| Preprocessing (ARM CPU: padding, BGR to RGB, 0..1, HWC to CHW) | 6.1 ms | 6.1 ms |
| Inference (copy to GPU, TensorRT FP16, copy back) | 75.2 ms | 76.3 ms |
| Decoding + NMS | 1.0 ms | 2.6 ms |
| **Total** | **82.2 ms** | **85.0 ms** |

GPU compute alone (trtexec): 70.8 ms median, see [docs/jetson_trtexec_fp16.txt](../docs/jetson_trtexec_fp16.txt).
For comparison, the laptop's Intel Arc GPU with OpenVINO takes 5.7 ms end to end (see main README).

**Findings**
- Same detections as on the laptop, so the speed numbers are measured on equal quality.
- Very stable timing: p99 is 3 % above the median.
- The Nano (2019, 128 CUDA cores) runs this 800 px model at about 12 frames per second.

Next: own CUDA preprocessing kernel (replaces the 6 ms on the ARM CPU), smaller input sizes
(speed vs accuracy), power measurement.