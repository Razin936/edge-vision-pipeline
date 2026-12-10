# Edge Vision Pipeline

Real-time image processing and computer vision pipeline, from camera to edge deployment.

- Classical image processing (OpenCV, C++) and deep learning (PyTorch, YOLO)
- Training data generated in the CARLA simulator, validated on real images
- Edge deployment: NVIDIA Jetson (TensorRT, own CUDA kernel) and Intel OpenVINO in C++ (CPU, GPU, NPU; FP16 and INT8)
- Industrial module: GenICam camera acquisition and anomaly detection
- Closed-loop scenario tests and image-replay regression tests in CI


## Edge AI at a glance

<img src="docs/images/jetson_nano_board.jpg" alt="Jetson Nano" width="260" align="right">

Same YOLO26n detector, same 400 test images, accuracy checked box by box against the Python reference:

| Platform | Runtime | Latency per frame | Board power | Same boxes as reference |
|---|---|---|---|---|
| **NVIDIA Jetson Nano** | **TensorRT FP16 + own CUDA kernel** | **74 ms** (MAXN), 107 ms (5 W) | **3.1 W** | 99.6 %, recall unchanged |
| Intel Core Ultra laptop, Arc GPU | OpenVINO FP16, C++ | 5.7 ms | | 99.8 % |
| Intel Core Ultra laptop, CPU | OpenVINO INT8, C++ | 19.4 ms | | 91.9 %, recall -1.2 pp |
| Intel Core Ultra laptop, CPU | PyTorch (baseline) | 63 ms (inference only) | | reference |

Details: [Jetson Nano: TensorRT and CUDA](jetson/README.md) and the section "Edge deployment: OpenVINO in C++" below.

<br clear="right">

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
train = Town01, 03, 04, 10HD (1,487 images, about 10 % without objects),
validation = Town05 (400), test = Town02 (400). Town01 moved into training after the YOLO error analysis
(see Object detection); the lane baseline below was evaluated with the earlier split.

Full class counts per split, town and weather: [docs/dataset_stats.md](docs/dataset_stats.md)


## Reproduce

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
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


### Lane pixel mask

A pixel counts as lane paint if it is a thin bright stripe (at least 24 grey levels brighter than the road within 0.75 m) or a thin yellow stripe (yellow colour and narrower than 0.75 m, which removes yellow cars). The thresholds come from a grid search over 1,600 frames of the training towns (`lane_eval`), scored against CARLA ground truth on the road surface with 10 cm tolerance:

| Weather | Precision | Recall |
|---|---|---|
| Clear noon | 79 % | 66 % |
| Clear sunset | 33 % | 76 % |
| Fog | 91 % | 83 % |
| Rain noon | 15 % | 72 % |
| Rain night | 41 % | 80 % |

Low precision in rain and at sunset comes from reflections on the road surface, which look like paint. A threshold relative to road brightness was tested and gave no gain, so it is switched off. Clutter off the road (sidewalks, cars) is handled by the line search.

![Lane pixels](docs/images/sample_lane_pixels.png)

Green: correct, red: false alarm, blue: missed (rain, Town10HD).

### Lane detection (line search and fit)

Sliding windows follow each own-lane line on the paint mask. Each window locks on its densest column, so spread-out clutter is ignored. A curve x = a z² + b z + c is then fitted in metres, with one outlier-removal pass. The whole chain (warp, mask, search, fit) takes about 2.5 ms per frame on a laptop CPU (median processing time, image already in memory).

The paint mask also requires road on both sides of a stripe (0.3 m to the left and right), because kerbs and road edges have road on one side only. This filter was added after the pixel-level grid search above and evaluated at line level.

![Lane fit](docs/images/sample_lane_fit.png)

**Evaluation** with `lane_line_eval` against CARLA ground truth. A line counts as correct within 30 cm of real paint at 4 to 8 m; the error is the sideways distance to the paint centre. All design choices were tuned on the training towns and checked on the validation town; the test town was run once with the final settings.

Training towns (Town03, 04, 05, 10HD; 1,600 frames):

| Weather | Recall | Wrong lines | Median error at 5 / 10 / 20 m | p95 at 5 m |
|---|---|---|---|---|
| Clear noon | 70 % | 32 of 430 (7 %) | 1 / 1 / 2 cm | 7 cm |
| Clear sunset | 65 % | 28 of 420 (7 %) | 1 / 2 / 2 cm | 7 cm |
| Fog | 84 % | 15 of 496 (3 %) | 1 / 1 / 1 cm | 7 cm |
| Rain noon | 61 % | 56 of 430 (13 %) | 2 / 3 / 4 cm | 10 cm |
| Rain night | 81 % | 53 of 545 (10 %) | 1 / 2 / 2 cm | 12 cm |

Generalisation (dry = clear noon, clear sunset, fog; rain = rain noon, rain night):

| Towns | Dry: recall | Dry: wrong lines | Rain: recall | Rain: wrong lines |
|---|---|---|---|---|
| Training (Town03, 04, 05, 10HD) | 73 % | 6 % | 71 % | 11 % |
| Validation (Town01) | 98 % | 21 % | 14 % | 89 % |
| Test (Town02, run once) | 89 % | 29 % | 10 % | 92 % |

Findings:

- When a line is found on paint, it is accurate to about 1 cm (median) in all towns.
- The old-style towns (Town01, Town02) mostly have no edge lines, so the detector reports kerbs and road edges where no paint exists. The "road on both sides" filter cut wrong lines in dry weather on the test town from 39 % to 29 %.
- On wet roads without edge lines, reflections look like paint with road on both sides: 92 % of reported lines are wrong. A brightness-based method cannot separate them. This is the motivation for a learned detector and for tracking over time.
- Plausibility checks (lane width, parallel lines) were measured and left off. They removed about 3 correct lines for every wrong one, because they detect an inconsistent pair but cannot tell which line is wrong.

![Failure case](docs/images/sample_lane_failure_rain.png)

Failure case (Town01, rain, validation town): with no visible paint, the detector locks onto road edges and reflections.


Build:
    cmake -S classical -B classical\build
    cmake --build classical\build --config Release


## Object detection (YOLO26n)

YOLO26n (Ultralytics, COCO-pretrained, 2.4 M parameters) fine-tuned on the auto-labelled CARLA data at 800 px on a free Colab T4 GPU (`ml/train_yolo.ipynb`). Split by town: train Town01, 03, 04, 10HD; validation Town05; test Town02 (never used for training or model selection).

**Error analysis that changed the dataset.** The first model (trained without Town01) reached 0.79 mAP50 for traffic lights on the training towns but only 0.08 on an old-style town. Box sizes were comparable (`ml/label_sizes.py`), so the cause was not scale: the old-style towns use a different traffic-light design that never appeared in training. Moving Town01 into training fixed most of it on the unseen test town:

| Test town (Town02), mAP50 | All | Car | Truck | Pedestrian | Cyclist | Traffic light | Traffic sign |
|---|---|---|---|---|---|---|---|
| v1: trained without Town01 | 0.46 | 0.68 | 0.36 | 0.58 | 0.60 | 0.05 | 0.49 |
| v2: trained with Town01 | 0.56 | 0.70 | 0.35 | 0.63 | 0.66 | 0.35 | 0.65 |

v2 per weather on the test town (80 images each, so per-class values are noisy):

| Weather | mAP50 | Traffic light |
|---|---|---|
| Fog | 0.62 | 0.60 |
| Clear noon | 0.61 | 0.49 |
| Clear sunset | 0.53 | 0.15 |
| Rain noon | 0.48 | 0.38 |
| Rain night | 0.35 | 0.15 |

All values: `docs/yolo_test_town02.csv`. Inference: 4.7 ms per image on a T4 (batch 16, 800 px).

![YOLO, test town, clear noon](docs/images/yolo_test_clear_noon.jpg)

![YOLO, test town, rain at night](docs/images/yolo_test_rain_night.jpg)

Findings:

- One old-style town in training raised traffic-light mAP50 on the unseen old-style test town from 0.05 to 0.35, still well below modern traffic lights (0.61 on Town05): the training data needs to cover every object design that appears in deployment.
- Trucks are often predicted as cars (26 % on the validation town), which keeps truck mAP50 at about 0.35.
- Rain at night is the hardest condition (mAP50 0.35); trucks are almost never found there.
- Training curves and validation confusion matrix: `docs/images/yolo_v2_training_curves.png`, `docs/images/yolo_v2_confusion_val.png`. More test images: `docs/images/yolo_test_*.jpg`.


## Sim-to-real: CARLA model on real photos (KITTI)

How well does a model trained only in simulation work on real images, and does the synthetic data still help when some real images are available? Test set: 1,496 real KITTI images (Ultralytics KITTI validation split), classes mapped to this project (van to car, person_sitting to pedestrian, tram and misc dropped; KITTI has no traffic lights or signs). Few-shot runs used 100 or 500 KITTI training images; a separate 200-image dev set chose the epoch, and the test set was only used for the final numbers. Same settings for all runs (YOLO26n, 800 px, single seed).

| Model | Real training images | mAP50 | Car | Truck | Pedestrian | Cyclist |
|---|---|---|---|---|---|---|
| CARLA only (zero-shot) | 0 | 0.26 | 0.61 | 0.09 | 0.25 | 0.09 |
| CARLA + KITTI | 100 | 0.51 | 0.85 | 0.57 | 0.44 | 0.18 |
| COCO + KITTI (no CARLA) | 100 | 0.52 | 0.86 | 0.57 | 0.50 | 0.14 |
| CARLA + KITTI | 500 | 0.69 | 0.91 | 0.80 | 0.55 | 0.48 |
| COCO + KITTI (no CARLA) | 500 | 0.71 | 0.91 | 0.80 | 0.58 | 0.53 |

| CARLA only (zero-shot) | CARLA + 500 real images |
|---|---|
| ![zero-shot](docs/images/kitti_zeroshot_crowd.jpg) | ![after 500 real images](docs/images/kitti_carla500_crowd.jpg) |

Findings:

- Sim-to-real gap: 0.56 mAP50 on an unseen CARLA town, 0.26 on real images. Cars transfer well (0.61); trucks, pedestrians and cyclists do not, because CARLA has only a few dozen 3D models of each while the real world has far more variety.
- Real data matters most: 100 real images double the zero-shot score, 500 reach about 0.7.
- CARLA pre-training speeds up adaptation (with 100 real images about +0.10 mAP50 on the dev set in the first epochs) but ends equal to a COCO start within noise. For common classes, the main value of simulation in this project is exact ground truth (depth, lane paint) and closed-loop testing, not pre-training.
- 800 px and 1280 px gave the same zero-shot result (0.258 vs 0.256), so 800 px is used (2.1 ms vs 5.0 ms inference per image on a T4).
- Next experiments: mixed sim and real training, domain randomization, several seeds.

All values: `docs/kitti_sim2real_results.csv`. More examples: `docs/images/kitti_*.jpg`. KITTI images: KITTI Vision Benchmark Suite (Geiger et al.), CC BY-NC-SA 3.0.



## Traffic-light state classifier (own PyTorch CNN)

YOLO finds *where* a traffic light is. A small second network reads *what it shows* from the crop:
**red, yellow, green**, or **back** (camera behind the lamp face, lamps not visible).

**Labels from the simulator, not from colours.** The recorder saves the state of every light in every
frame (`tl_states.jsonl`) and the direction each lamp head faces. Lamp direction = head box yaw + 90°,
verified against the road map (stop lines) for **420 of 420** car heads in 5 towns. Labels made from
colour rules would make the evaluation circular.

**Rare class collected on purpose.** In the normal light cycle, yellow gave only 24 training crops.
A second batch with all lights frozen at yellow (cars ignore lights) raised this to 364. The class mix
is therefore not natural, so results are reported per class and on natural crops only.

**Label definition fixed by error analysis.** The first version labelled 75° or more as back/side:
73 % of the validation errors were at 75 to 90°, and the crops showed lit lamps visible from the side.
Labels now follow visibility: state within 45°, back at 90° or more, grazing views (45 to 90°) skipped.
Validation errors fell from 88 to 16. Whether a light belongs to the ego lane is a separate geometric
step (light-to-lane association), not the classifier's job.

| | |
|---|---|
| Data | 3,784 crops: train 2,148 (Town01/03/10HD), val 876 (Town05), test 760 (Town02, old-style lights) |
| Model | TLNet: 4 conv blocks, 98k parameters, input 32 x 64 |
| Training | laptop CPU, 30 s; class weights; brightness, contrast, shift, mirror (no vertical flip, no colour change: lamp order and colour are the information) |

**Test town Town02, run once:**

| Method | Macro F1 (all / natural) | Red or yellow missed | Red read as green | Back read as green | Phantom red/yellow | CPU per crop |
|---|---|---|---|---|---|---|
| **TLNet** | **0.980 / 0.989** | **0** | **0** | 2 | 13 | 0.83 ms |
| Colour rule (HSV, tuned on train) | 0.909 / 0.839 | 9 | 0 | 3 | 33 | 0.06 ms |

| Error rate per weather | Clear noon | Sunset | Fog | Rain night | Rain noon |
|---|---|---|---|---|---|
| TLNet | 3.6 % | 0.0 % | 1.7 % | 2.1 % | 2.0 % |
| Colour rule | 11.9 % | 19.5 % | 6.3 % | 2.8 % | 1.3 % |

![TLNet on test crops](docs/images/tl_test_samples.png)
*Test crops with the TLNet prediction (R, Y, G, B = back). Red text = wrong, true label after "!".*

**Findings**
- 100 % recall for red, yellow and green on the unseen test town; no red read as green.
- All 15 errors are back views read as a lamp, mostly red; many show reddish brick walls behind the housing.
- Validation 0.986 vs test 0.980: the design decisions made on validation generalise.
- The colour rule is 14x faster but misses 9 red/yellow lights and has 2.5x more phantom lamps.
- Error rate falls with size: 4.8 % at 10 to 15 px, 0 % at 30 px and more.

**Known limitations:** heads smaller than 10 px are not classified; grazing views are excluded;
on validation, small yellow lamps in heavy rain were missed (16 of 245).

Label check: ![Crops per label](docs/images/tl_contact_sheet.png)


## Distance, tracking and time-to-collision

Chain per frame: YOLO box → distance from the box bottom → own tracker → closing speed → time-to-collision (TTC)
→ warning. Every stage is checked against CARLA ground truth: depth camera, true object ids and true velocities.

### Distance from the bottom of the box
The camera is 1.4 m above a flat road, so a point Z metres ahead appears fy·H/Z pixels below the horizon:
**Z = fy · H / (v_bottom − c_y)**. The error grows with Z²: one pixel is 0.2 m at 10 m but 2.9 m at 40 m.

The raw formula is **always too far** (typically +10 %), which is the dangerous direction for braking.
Using depth ground truth, the error splits into measured physical causes:

| Cause | Measured | Effect |
|---|---|---|
| Pedestrians stand on the sidewalk, not on the road | lowest point 0.156 m above the road | +13 % |
| Bumper sticks out in front of the tyre contact | car 0.68 m, truck 0.94 m | about +0.7 to 0.9 m |
| Formula used the pixel centre; objects touch the ground at its lower edge | | grows with distance |
| Bottom hidden by an object in front | box ends on the car body | +24 m (not corrected) |

Per-class corrections fitted on the training towns, **test town Town02** (perfect boxes):

| Step | Median error | Estimates > 10 % too far |
|---|---|---|
| Raw formula | 10.0 % | 49.7 % |
| + lower pixel edge | 7.4 % | 30.4 % |
| + contact height per class | 3.2 % | 17.7 % |
| + overhang per class | **2.7 %** | **9.9 %** |

**With YOLO boxes** (CPU, 47 ms per 800 px frame): the box bottom is within 2.5 px (p90).

| True distance | 0-10 m | 10-20 m | 20-30 m | 30-40 m | 40-60 m |
|---|---|---|---|---|---|
| Median distance error | 0.18 m | 0.34 m | 0.83 m | 1.71 m | 2.37 m |
| Detection recall | 96.5 % | 83.4 % | 60.4 % | 41.4 % | 41.1 % |

Close range is accurate; beyond 30 m the limit is the detector missing objects, not the geometry.

![YOLO distance](docs/images/distance_yolo_sample.jpg)
*Test town: estimated / true distance per detected object.*

### Tracking (own implementation)
Kalman filter per box (constant velocity, noise scaled with box size), Hungarian matching on box overlap, and a
second round in which unmatched tracks may take low-confidence boxes (ByteTrack idea). Data: 8 clips of 30 s at
10 Hz with true object ids from the instance images; settings tuned on the training clips only.

| Test town Town02 | Missed | False | ID switches | MOTA | IDF1 |
|---|---|---|---|---|---|
| Detector only (new id every frame) | 742 | 59 | 881 | -0.02 | 0.02 |
| IoU tracker (no motion model) | 842 | 20 | 38 | 0.454 | 0.552 |
| + Kalman filter | 839 | 17 | 29 | 0.463 | 0.569 |
| + low-confidence round | **756** | 105 | **28** | 0.461 | **0.591** |

The tracker takes 0.11 ms per frame. The remaining limit is detector recall in rain at night
(51 % missed vs 35 % at clear noon): a tracker bridges gaps but cannot create objects the detector never sees.

![Tracking](docs/images/tracking_sample.jpg)
*Test town, rain at night: same colour and number = same track; our car stops behind track #43 (12.8 m → 1.9 m, true 2.0 m).*

### Closing speed and time-to-collision
Closing speed = slope of a straight line through the track's last distances; TTC = distance / closing speed;
warning at TTC < 2.5 s. The window length is a real trade-off: 0.2 s is noisy (p90 speed error 5.7 m/s),
1.0 s is calm (2.2 m/s) but about 0.5 s late. 1.0 s was chosen on the training clips.

![TTC example](docs/images/ttc_example.png)
*Test town: our car approaches a car stopping at a red light. The warning comes at the same time as with the
true TTC; the 0.5 s lag of the speed estimate is visible when the car drives off.*

**Honest limit:** normal traffic produced only 11 approaching objects in our lane in 8 clips (1 in the test town),
because the autopilot keeps safe gaps. The chain works, but validating an AEB needs targeted scenarios
(braking lead car, stopped car, cut-in): that is step 8.

**Known limitations:** flat-road assumption fails on hills and non-road surfaces; hidden bottoms are not handled;
one overhang per class ignores the viewing direction; recall drops beyond 30 m and at night in rain.


## Edge deployment: OpenVINO in C++

Baseline: YOLO26n in PyTorch on the laptop CPU takes 63 ms per 800 x 800 frame. Deployed with Intel OpenVINO 2026.5
on the same laptop (Core Ultra 7 258V with CPU, Arc 140V integrated GPU and NPU), inference code in C++ (`inference/`).

**Accuracy per precision** (Ultralytics val, CPU, batch 1, 800 x 800). INT8 is post-training quantisation with NNCF,
calibrated on 372 images from the training towns only.

| Model | Size | Val (Town05) mAP50 | Test (Town02) mAP50 | Test mAP50-95 |
|---|---|---|---|---|
| PyTorch FP32 | 5.2 MB | 0.646 | 0.554 | 0.371 |
| OpenVINO FP32 | 9.7 MB | 0.646 | 0.554 | 0.371 |
| OpenVINO FP16 | 4.9 MB | 0.645 | 0.555 | 0.371 |
| OpenVINO INT8 | 2.6 MB | 0.635 | 0.550 | 0.364 |

**Pure inference latency per device** (200 runs, latency mode):

| Device | FP32 | FP16 | INT8 | p99 |
|---|---|---|---|---|
| PyTorch, CPU | 63 ms | | | 100 ms |
| OpenVINO, CPU | 41 ms | 37 ms | 27 ms | 56 to 79 ms |
| **OpenVINO, Arc GPU** | **3.2 ms** | 3.2 ms | 3.4 ms | **3.7 to 4.2 ms** |
| OpenVINO, NPU | 5.9 ms | 5.7 ms | 6.2 ms | 6.8 to 11 ms |

**C++ application:** letterbox preprocessing written straight into the input tensor, inference, decoding of the
13,125 candidate boxes, per-class NMS; the traffic-light classifier (TLNet) runs on every detected traffic light.

- **Parity:** C++ on the CPU is bit-identical to Python (1,317 of 1,317 test boxes, 0.0 px difference). GPU and NPU
  (FP16 inside) give 99.8 % identical boxes with unchanged recall (0.503). INT8: 92 % identical, recall 0.491 (−1.2 pp).
- **End-to-end per frame** (preprocess + inference + decode + NMS, 400 test frames):
  CPU FP32 38.3 ms (p99 82.3), CPU INT8 19.4 ms (p99 36.7), **GPU 5.7 ms (p99 7.3)**, NPU 11.5 ms (p99 14.4).
- **TLNet in C++:** macro F1 0.980 (identical to Python), 0.11 ms per crop (PyTorch 0.83 ms), 4 crops in 0.28 ms.
- **Full step, YOLO on the GPU + TLNet on the CPU:** 5.6 ms median, 7.9 ms p99 per frame (172 traffic lights in 400 frames).

![C++ pipeline](docs/images/pipeline_cpp_sample.jpg)
*C++ pipeline on the test town: YOLO boxes, traffic lights coloured by the state TLNet reads, with its probability.*

**Findings**
- The device matters more than the precision: the GPU is 20x faster than PyTorch on the CPU. INT8 only helps on the
  CPU (41 → 27 ms); the GPU and NPU compute in FP16 internally, so INT8 gives them no gain for this small model.
- Worst cases decide real-time suitability: the CPU's p99 reaches twice its median (it shares time with the OS);
  the GPU stays within 30 % of its median.
- Preprocessing is now 27 % of the GPU frame time (1.5 of 5.7 ms): the next optimisation is to move it into the
  model on the GPU (OpenVINO PrePostProcessor).
- Not measured: power consumption, the main reason to choose the NPU in a real product.

Possible next steps: preprocessing on the GPU, distance and tracker in C++, asynchronous pipelining
(next frame's inference while the current one is post-processed), power measurement.

Build (OpenVINO 2026.5 archive and OpenCV 5.1.0):
    cmake -S inference -B inference\build -DOpenCV_DIR=<opencv>\build -DOpenVINO_DIR=<openvino>\runtime\cmake
    cmake --build inference\build --config Release



## Closed-loop AEB over CAN

Distributed Automatic Emergency Braking (AEB) architecture using Python for perception and vehicle control,
MATLAB/Simulink for braking decisions, and Vector Virtual CAN for communication without physical hardware.

### CAN communication and DBC

Classical CAN at 500 kbit/s, standard 11-bit identifiers and 8-byte payloads.
A shared DBC database (`can/aeb.dbc`) defines message layouts, signal scaling, physical units and ECU responsibilities.

| Message | CAN ID | Sender | Signals |
|---|---|---|---|
| ObjectInfo | 0x100 | Camera ECU | Distance, closing speed, TTC, object class, validity |
| AEB_Request | 0x200 | AEB ECU | Braking state, requested deceleration |
| VehicleState | 0x300 | Vehicle Bridge | Ego speed, applied brake |

### End-to-end communication protection

Implemented in Python (`can/e2e.py`) and MATLAB (`simulink/crc8_j1850.m`).

- CRC-8/SAE-J1850: polynomial 0x1D, initial value 0xFF, final XOR 0xFF.
- CRC calculated over the first seven payload bytes and stored in the eighth byte.
- 4-bit rolling alive counter (0 to 15) with automatic wrap-around.
- Counter validation tolerates one missed message and rejects repeated counters and unexpected jumps.
- Protection inspired by automotive E2E concepts, not a complete AUTOSAR E2E implementation.

### Communication and fault injection results

Test environment: Windows 11, MATLAB R2025b, Vehicle Network Toolbox,
Vector Virtual CAN, python-can 4.6.1 and cantools 45.3.0.

| Test | Result |
|---|---|
| Python to MATLAB communication | PASS |
| MATLAB to Python communication | PASS |
| Shared DBC decoding | All 7 ObjectInfo signals matched |
| Standard CRC8 test vector | 0x4B in Python and MATLAB |
| Received protected payload CRC | 0xDB in Python and MATLAB |
| Single-bit corruption detection | Detected in both implementations |
| Frozen alive counter | Rejected |
| Unexpected counter jump | Rejected |
| One missed message | Accepted |
| Counter wrap-around | PASS |

Example protected ObjectInfo message:

    CAN ID: 0x100
    Payload: 0E 06 E2 04 0C 10 00 DB

MATLAB decoded the transmitted physical values correctly:

| Signal | Decoded value |
|---|---|
| Object distance | 15.5 m |
| Closing speed | 12.5 m/s |
| Time to collision | 1.2 s |
| Object class | Car |
| Object validity | 1 |
| Alive counter | 0 |
| CRC8 | 0xDB |

**Fault injection:** changing the first payload byte from 0x0E to 0x0F
changes the calculated CRC from 0xDB to 0x86. MATLAB detects the mismatch.

**Findings**

- Bidirectional communication between Python and MATLAB works without physical CAN hardware.
- Both environments interpret the same DBC signal definitions correctly.
- Independent Python and MATLAB CRC implementations produce identical results for the tested vectors.
- Single-bit corruption is detected in both implementations.
- Alive counter validation detects repeated counters and unexpected jumps.

All 21 recorded smoke-test checks passed.

![CAN CRC verification and fault injection](docs/images/can_smoke_test.png)

*MATLAB CRC verification: the original CAN payload passes the integrity check, while single-bit corruption is detected successfully.*

Full results: [docs/can_smoke_results.csv](docs/can_smoke_results.csv).

**Known limitations:** continuous real-time communication, timeout monitoring,
controller fault recovery, Simulink AEB decision logic and closed-loop
CARLA validation are not yet tested.


## Edge deployment: NVIDIA Jetson Nano (TensorRT and CUDA)

The same detector on an NVIDIA Jetson Nano 4 GB (JetPack 4.6.1, CUDA 10.2, TensorRT 8.2), in C++ (`jetson/`):

- **TensorRT FP16 engine** from ONNX (opset 13); all layers run on the GPU.
- **Same detections as on the laptop:** 1,319 boxes, 99.6 % identical to the Python reference, mean shift 0.2 px,
  recall unchanged (0.503).
- **Own CUDA preprocessing kernel** (one thread per output pixel: padding, BGR to RGB, 0..1, HWC to CHW):
  5.3x faster than OpenCV on the ARM CPU (9.9 to 1.9 ms), whole frame 82 to 74 ms, identical detections.
- **Power** (on-board sensors): 3.1 W for the whole board while detecting in 5 W mode, about 0.33 J per frame.
- **Lesson:** the power supply is part of the design. MAXN switched the board off on a micro-USB charger under
  full GPU load, because the current peaks, not the average, decide.

Full setup, build steps and results: [jetson/README.md](jetson/README.md).



Status: MVP complete, plus traffic-light state classifier, distance and tracking, OpenVINO C++ deployment, NVIDIA Jetson deployment (TensorRT, own CUDA kernel, power), and virtual CAN with E2E protection (Python and MATLAB). Next: closed-loop AEB scenarios in CARLA.
