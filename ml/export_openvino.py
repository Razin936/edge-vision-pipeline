"""Export the YOLO26n CARLA model to OpenVINO IR in FP32, FP16 and INT8.

INT8 is post-training quantisation with NNCF: a few hundred images run through the model to measure value
ranges. Calibration images come from the TRAINING towns only (Ultralytics would use the 'val' split by default,
so a small dataset file is written in which 'val' points to the train images). Validation (Town05) and test
(Town02) stay unseen. Input fixed at 800 x 800, the training size.
Folder names must end in '_openvino_model': that is how Ultralytics recognises the format.

Run: python ml/export_openvino.py
Output: ml/weights/fp32_openvino_model/, fp16_openvino_model/, int8_openvino_model/ (git-ignored)
"""

import shutil
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = REPO_ROOT / "ml" / "weights" / "yolo26n_carla_v2.pt"
DATA_YAML = REPO_ROOT / "data" / "yolo" / "dataset.yaml"
CALIB_YAML = REPO_ROOT / "ml" / "weights" / "calib_train.yaml"
OUT_DIR = REPO_ROOT / "ml" / "weights"
IMGSZ = 800
CALIB_FRACTION = 0.25   # share of the training images used for INT8 calibration


def write_calibration_yaml():
    """Copy of the dataset file in which 'val' points to the training images."""
    d = yaml.safe_load(DATA_YAML.read_text())
    base = Path(d.get("path", DATA_YAML.parent))
    if not base.is_absolute():
        base = (DATA_YAML.parent / base) if (DATA_YAML.parent / base).exists() else (REPO_ROOT / base)
    calib = {"path": str(base.resolve()), "train": d["train"], "val": d["train"], "names": d["names"]}
    CALIB_YAML.write_text(yaml.safe_dump(calib, sort_keys=False))
    print(f"Calibration dataset: {CALIB_YAML} (val -> {d['train']})")


def export(name, **kwargs):
    start = time.time()
    exported = Path(YOLO(str(WEIGHTS)).export(format="openvino", imgsz=IMGSZ, **kwargs))
    target = OUT_DIR / name
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(exported), str(target))
    size_mb = sum(f.stat().st_size for f in target.glob("*.bin")) / 1e6
    print(f"==> {name}: {target}, weights {size_mb:.1f} MB, {time.time() - start:.0f} s\n", flush=True)


def main():
    write_calibration_yaml()
    export("fp32_openvino_model", half=False)
    export("fp16_openvino_model", half=True)
    export("int8_openvino_model", int8=True, data=str(CALIB_YAML), fraction=CALIB_FRACTION)


if __name__ == "__main__":
    main()