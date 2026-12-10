# NVIDIA Jetson Nano: TensorRT and CUDA

![Jetson Nano used for this project](../docs/images/jetson_nano_board.jpg)
*The Jetson Nano used here: powered over micro-USB, connected over Ethernet, controlled headless over SSH.*

Same YOLO26n model as in `ml/` and `inference/`, deployed on an NVIDIA Jetson Nano with TensorRT.

## Board and software
- Jetson Nano Developer Kit, 4 GB (Maxwell GPU, 128 CUDA cores), power mode MAXN (10 W)
- JetPack 4.6.1 (L4T 32.7.1, Ubuntu 18.04), CUDA 10.2, TensorRT 8.2.1
- Headless setup: SD card flashed with balenaEtcher, first-boot configuration over the micro-USB
  serial console, then SSH over Ethernet
- 4 GB extra swap file (engine building needs more than the 4 GB RAM)
- Power: a wall charger (5 V, at least 2.5 A) is required; laptop USB power shut the board off under GPU load

## Model conversion
On the laptop (Ultralytics 8.4.223), fixed input 800 x 800, ONNX opset 13 (supported by TensorRT 8.2):

    python -c "from ultralytics import YOLO; YOLO('ml/weights/yolo26n_carla_v2.pt').export(format='onnx', imgsz=800, opset=13, simplify=True)"
    scp ml\weights\yolo26n_carla_v2.onnx <user>@<jetson-ip>:~/edge-vision/models/

On the Jetson:

    /usr/src/tensorrt/bin/trtexec --onnx=yolo26n_carla_v2.onnx --saveEngine=yolo26n_fp16.engine --fp16 --workspace=1024

## First result (FP16, 800 x 800, MAXN)
All layers run on the GPU. Engine build 986 s (one-time), engine size 10 MB.

| Metric | Value |
|---|---|
| GPU compute, median | 70.8 ms |
| End to end (incl. copies), median | 71.6 ms |
| End to end, p99 | 78.8 ms |
| Throughput | 13.9 frames/s |

Summary: [docs/jetson_trtexec_fp16.txt](../docs/jetson_trtexec_fp16.txt). For comparison, the same model with
OpenVINO on the laptop's Intel Arc GPU takes 3.2 ms (see main README).

Next: accuracy check against the Python reference, smaller input sizes, own CUDA preprocessing kernel,
power measurement.