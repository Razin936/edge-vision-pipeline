# NVIDIA Jetson Nano: TensorRT and CUDA

![Jetson Nano used for this project](../docs/images/jetson_nano_board.jpg)
*The Jetson Nano used here: powered over micro-USB, connected over Ethernet, controlled headless over SSH.*

Same YOLO26n model as in `ml/` and `inference/`, deployed on an NVIDIA Jetson Nano with TensorRT and an own
CUDA kernel for preprocessing. The C++ detector (`src/yolo_tensorrt.hpp`) is a port of the OpenVINO detector in
`inference/src/`: identical preprocessing, decoding and NMS, only the inference engine differs.

## Board and software
- Jetson Nano Developer Kit, 4 GB (Maxwell GPU, 128 CUDA cores)
- JetPack 4.6.1 (L4T 32.7.1, Ubuntu 18.04), CUDA 10.2, TensorRT 8.2.1, OpenCV 4.1.1, GCC 7.5, CMake 3.10
- Headless setup: SD card flashed with balenaEtcher, first-boot configuration over the micro-USB
  serial console, then SSH over Ethernet
- 4 GB extra swap file (engine building needs more than the 4 GB RAM)

## Model conversion
On the laptop (Ultralytics 8.4.223), fixed input 800 x 800, ONNX opset 13 (supported by TensorRT 8.2):

    python -c "from ultralytics import YOLO; YOLO('ml/weights/yolo26n_carla_v2.pt').export(format='onnx', imgsz=800, opset=13, simplify=True)"
    scp ml\weights\yolo26n_carla_v2.onnx <user>@<jetson-ip>:~/edge-vision/models/

On the Jetson (FP16 engine, all layers run on the GPU, one-time build 986 s, engine 10 MB):

    /usr/src/tensorrt/bin/trtexec --onnx=yolo26n_carla_v2.onnx --saveEngine=yolo26n_fp16.engine --fp16 --workspace=1024

## Own CUDA preprocessing kernel
`src/preprocess_cuda.cu`: one GPU thread per output pixel (640,000 threads in 16 x 16 blocks) does the
letterbox padding, resize, BGR to RGB, scaling to 0..1 and the HWC to CHW layout change in one pass.
Only the raw 8-bit camera image (1.4 MB) is copied to the GPU instead of the prepared float tensor (7.7 MB).
The benchmark switches between OpenCV on the ARM CPU and the kernel (`cpu` / `gpu` argument).

## Build and run on the Jetson

    git clone https://github.com/Razin936/edge-vision-pipeline.git repo
    cd repo/jetson && mkdir -p build && cd build && cmake .. && make -j4
    ./detect_bench_trt <yolo26n_fp16.engine> <test image folder> 400 <detections.csv> gpu

## Results (test town Town02, 400 images, 800 x 600 input, FP16)

**Accuracy:** compared box by box with the Python reference (`ml/parity_cpp.py`, `docs/cpp_parity.csv`):

| Result | Boxes | Matched | Mean box shift | Precision | Recall |
|---|---|---|---|---|---|
| Python reference (FP32, CPU) | 1,317 | 100 % | 0 px | 0.728 | 0.503 |
| Jetson Nano, TensorRT FP16, OpenCV preprocessing | 1,319 | 99.6 % | 0.2 px | 0.727 | 0.503 |
| **Jetson Nano, TensorRT FP16, CUDA kernel preprocessing** | 1,319 | 99.6 % | 0.2 px | 0.727 | 0.503 |
| Laptop Arc GPU, OpenVINO (FP16 inside) | 1,324 | 99.8 % | 0.2 px | 0.725 | 0.503 |

The CUDA kernel gives exactly the same detections as OpenCV. The small differences to the reference come
only from FP16 rounding; recall is unchanged.

**Latency per frame, MAXN (10 W mode), C++ end to end, median / p99:**

| Stage | OpenCV on the ARM CPU | **Own CUDA kernel** |
|---|---|---|
| Preprocessing incl. copy to the GPU | 9.9 / 10.1 ms | **1.9 / 2.0 ms** |
| Inference (TensorRT FP16, copy back) | 71.3 / 72.8 ms | 71.3 / 72.0 ms |
| Decoding + NMS | 1.0 / 2.6 ms | 0.9 / 1.6 ms |
| **Total** | 82.2 / 85.0 ms | **74.1 / 75.4 ms** |

GPU compute alone (trtexec): 70.8 ms median, see [docs/jetson_trtexec_fp16.txt](../docs/jetson_trtexec_fp16.txt).
For comparison, the laptop's Intel Arc GPU with OpenVINO takes 5.7 ms end to end (see main README).

## Power (on-board sensors, tegrastats)

| Power mode | Latency (median / p99) | Board power while detecting | Idle | Energy per frame |
|---|---|---|---|---|
| MAXN (10 W) | 74.1 / 75.4 ms | not measured (see below) | | |
| **5 W** | 106.6 / 107.7 ms | **3.1 W average, 4.1 W peak** (GPU rail 0.9 W) | 1.1 W | about 0.33 J |

Same 1,319 detections in both modes. Details: [docs/jetson_power.txt](../docs/jetson_power.txt).
MAXN under full GPU load switched the board off twice on a micro-USB charger (voltage drop under current
peaks), so power was measured in 5 W mode. A 5 V / 4 A barrel-jack supply (J48 jumper) is the fix for MAXN.

**Findings**
- Same detections as on the laptop, so the speed numbers are measured on equal quality.
- The CUDA kernel makes preprocessing 5.3x faster and the whole frame 10 % faster, mostly because 5x less
  data crosses to the GPU.
- Very stable timing: p99 is within 2 % of the median with the kernel.
- The whole board detects at about 3 W: 9.4 frames per second in 5 W mode, 13.5 in MAXN.
- Power supply is part of the system design: the board's peak current, not its average, decides whether a
  supply is adequate.