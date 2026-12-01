"""Accuracy of the YOLO26n CARLA model as PyTorch and as OpenVINO FP32, FP16 and INT8.

All versions are measured with identical settings (CPU, batch 1, square 800 x 800 input, Ultralytics val),
on validation (Town05) and test (Town02). The PyTorch number is re-measured here under these settings,
so the comparison is fair (step 4 used batch 16 with rectangular images).

Run after ml/export_openvino.py:  python ml/eval_openvino.py
Output: docs/openvino_accuracy.csv
"""

import csv
from pathlib import Path

import yaml
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "ml" / "weights"
DATA_YAML = REPO_ROOT / "data" / "yolo" / "dataset.yaml"
OUT_CSV = REPO_ROOT / "docs" / "openvino_accuracy.csv"

MODELS = {
    "PyTorch FP32": WEIGHTS_DIR / "yolo26n_carla_v2.pt",
    "OpenVINO FP32": WEIGHTS_DIR / "fp32_openvino_model",
    "OpenVINO FP16": WEIGHTS_DIR / "fp16_openvino_model",
    "OpenVINO INT8": WEIGHTS_DIR / "int8_openvino_model",
}


def split_yaml(split):
    """Dataset file in which 'val' points to the images of the given split."""
    d = yaml.safe_load(DATA_YAML.read_text())
    base = Path(d.get("path", DATA_YAML.parent))
    if not base.is_absolute():
        base = (DATA_YAML.parent / base) if (DATA_YAML.parent / base).exists() else (REPO_ROOT / base)
    target = WEIGHTS_DIR / f"eval_{split}.yaml"
    target.write_text(yaml.safe_dump({"path": str(base.resolve()), "train": d["train"],
                                      "val": d.get(split, f"images/{split}"), "names": d["names"]}, sort_keys=False))
    return target, d["names"]


def main():
    rows = []
    for split, town in (("val", "Town05"), ("test", "Town02")):
        data, names = split_yaml(split)
        names = names if isinstance(names, dict) else dict(enumerate(names))
        for label, path in MODELS.items():
            m = YOLO(str(path), task="detect").val(data=str(data), imgsz=800, batch=1, device="cpu", rect=False,
                                                   plots=False, verbose=False)
            per_class = {names[int(c)]: round(float(ap), 3) for c, ap in zip(m.box.ap_class_index, m.box.ap50)}
            row = {"split": split, "model": label, "mAP50": round(float(m.box.map50), 4),
                   "mAP50_95": round(float(m.box.map), 4), **{f"AP50_{k}": v for k, v in per_class.items()}}
            rows.append(row)
            print(f"==> {split} ({town}) {label:<14} mAP50 {row['mAP50']:.3f}  mAP50-95 {row['mAP50_95']:.3f}  | "
                  + "  ".join(f"{k} {v:.2f}" for k, v in per_class.items()), flush=True)

    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()