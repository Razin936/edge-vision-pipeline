"""Export TLNet (traffic-light state CNN) to OpenVINO IR and check it against PyTorch on the test crops.

Converted directly from PyTorch with openvino.convert_model (no ONNX file needed). The batch size stays
flexible (-1), so the C++ program can classify all traffic lights of a frame in one call.
Preprocessing is unchanged: resize to 32 x 64 (bilinear), BGR, values 0..1; the -0.5 is inside the model.

Run: python ml/export_tlnet.py
Output: ml/weights/tlnet_openvino/tlnet.xml and tlnet.bin (git-ignored)
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import torch

from tl_model import INPUT_H, INPUT_W, LABELS, TLNet, confusion, preprocess, scores

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = REPO_ROOT / "ml" / "runs" / "tl_classifier"
CROPS_DIR = REPO_ROOT / "data" / "tl_crops"
OUT_DIR = REPO_ROOT / "ml" / "weights" / "tlnet_openvino"


def main():
    model = TLNet()
    model.load_state_dict(torch.load(RUN_DIR / "best.pt"))
    model.eval()

    ov_model = ov.convert_model(model, example_input=torch.zeros(1, 3, INPUT_H, INPUT_W),
                                input=[ov.PartialShape([-1, 3, INPUT_H, INPUT_W])])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, OUT_DIR / "tlnet.xml", compress_to_fp16=False)
    print(f"Saved {OUT_DIR / 'tlnet.xml'}: input {ov_model.inputs[0].get_partial_shape()}, "
          f"output {ov_model.outputs[0].get_partial_shape()}")

    rows = [r for r in csv.DictReader((CROPS_DIR / "index.csv").open()) if r["split"] == "test"]
    x = torch.stack([preprocess(cv2.imread(str(CROPS_DIR / r["file"]))) for r in rows])
    y = np.array([LABELS.index(r["label"]) for r in rows])

    with torch.no_grad():
        logits_pt = model(x).numpy()
    compiled = ov.Core().compile_model(str(OUT_DIR / "tlnet.xml"), "CPU")
    logits_ov = compiled(x.numpy())[0]

    pred_pt, pred_ov = logits_pt.argmax(1), logits_ov.argmax(1)
    print(f"Test crops: {len(rows)}")
    print(f"Max |logit difference| PyTorch vs OpenVINO: {np.abs(logits_pt - logits_ov).max():.2e}")
    print(f"Same decision: {100 * np.mean(pred_pt == pred_ov):.2f} %")
    print(f"Macro F1 PyTorch {scores(confusion(y, pred_pt))[3]:.3f}, OpenVINO {scores(confusion(y, pred_ov))[3]:.3f}")


if __name__ == "__main__":
    main()