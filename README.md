# Edge Vision Pipeline

Real-time image processing and computer vision pipeline, from camera to edge deployment.

- Classical image processing (OpenCV, C++) and deep learning (PyTorch, YOLO)
- Training data generated in the CARLA simulator, validated on real images
- Edge deployment: OpenVINO (Intel) and TensorRT (NVIDIA Jetson), INT8
- Industrial module: GenICam camera acquisition and anomaly detection
- Closed-loop scenario tests and image-replay regression tests in CI


## Sample output

One moment recorded by four synchronized cameras (CARLA Town10, 800×600):

| RGB (model input) | Depth (near = dark, far = bright) |
|---|---|
| ![RGB](docs/images/sample_rgb.png) | ![Depth](docs/images/sample_depth.png) |
| **Semantic segmentation (class per pixel)** | **Instance segmentation (one colour per object)** |
| ![Semantic](docs/images/sample_semantic.png) | ![Instance](docs/images/sample_instance.png) |

Recording settings and camera intrinsics: [docs/sample_meta.json](docs/sample_meta.json)
**Automatic YOLO labels:** boxes for cars, trucks, pedestrians, cyclists and signs come from
instance segmentation; traffic lights are projected from their 3D lamp-head boxes using the
camera pose and intrinsics.

![Automatic labels](docs/images/sample_labels.png)

Labels stay exact at night and in rain, because they come from segmentation, not from the image
(Town03, heavy rain at night, frames saved every 4 m driven):

![Night labels](docs/images/sample_labels_night.png)

## Dataset

2,400 automatically labelled frames from 30 recordings: 6 CARLA towns × 5 conditions
(clear noon, rain, fog, sunset, rain at night), one frame every 4 m driven.

Split by town, so validation and test use streets the model has never seen:
train = Town03, 04, 05, 10HD (1,400 images, at most 10% without objects),
validation = Town01 (400), test = Town02 (400).

Full class counts per split, town and weather: [docs/dataset_stats.md](docs/dataset_stats.md)


## Reproduce

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install carla==0.9.16 numpy opencv-python pygame dvc
# Record all 30 runs (CARLA 0.9.16 server running):
python carla_tools/batch_record.py
dvc add data/raw
# Build the YOLO dataset and statistics (only re-runs what changed):
dvc repro
```

Data is versioned with DVC: Git stores the fingerprints (`data/raw.dvc`, `dvc.lock`),
the pipeline is defined in `dvc.yaml`.


## Classical baseline (C++ / OpenCV)

First C++ OpenCV program (`classical/`, CMake, C++20, OpenCV 5.1.0). It loads a CARLA frame, converts it to grey, blurs it and runs Canny edge detection. This takes about 8 ms on 800 x 600 on a laptop CPU.

![Canny edges](docs/images/sample_edges.png)

Edges alone also pick up buildings, trees and puddles, so lane detection works on a bird's-eye view of the road instead.

### Bird's-eye view (inverse perspective mapping)

The top view is computed from the known camera geometry (height 1.4 m, fx = fy = 400, cx = 400, cy = 300, no tilt), not from hand-picked points. It covers 16 m width and 3 to 30 m ahead at 20 px per metre (1 px = 5 cm). The warp takes 0.22 ms (median of 100 runs, worst 1.9 ms).

![Bird's-eye view](docs/images/sample_bev.png)

Left: camera image with the mapped road area (green). Right: top view with a metre grid (yellow = camera centre line). The black triangles are outside the 90 degree field of view.

**Geometry check against ground truth** (`check_geometry`): for every road pixel, CARLA depth gives the true distance, which gives the camera height under the flat-road model. All distance bands from 2 to 17 m give 1.40 m (difference from the model: 0.2 cm), so the camera height and zero pitch are confirmed.

Build:
    cmake -S classical -B classical\build
    cmake --build classical\build --config Release


Status: project setup in progress