"""Where does TLNet make mistakes on the validation town? Errors by facing angle, crop size,
weather and data source, plus an image sheet of wrong crops.

Diagnosis on validation only (Town05); the test town stays untouched.
Run: python ml/tl_val_errors.py
"""

import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from tl_model import LABELS, TLNet, preprocess

REPO_ROOT = Path(__file__).resolve().parent.parent
CROPS_DIR = REPO_ROOT / "data" / "tl_crops"
RUN_DIR = REPO_ROOT / "ml" / "runs" / "tl_classifier"

ANGLE_BINS = [0, 15, 30, 45, 75, 90, 105, 135, 180.1]   # degrees between lamp direction and camera
SIZE_BINS = [10, 15, 20, 30, 50, 1000]                   # box height in pixels
SHORT = {"red": "R", "yellow": "Y", "green": "G", "back": "B"}


def numeric_table(rows, key, edges, title):
    print(f"\n{title}")
    print(f"{'range':<11}{'crops':>7}{'errors':>8}{'error %':>9}   most common errors (true->pred)")
    for lo, hi in zip(edges, edges[1:]):
        sel = [r for r in rows if lo <= float(r[key]) < hi]
        if sel:
            print_row(f"{lo:g}-{hi:g}", sel)


def category_table(rows, key, title):
    print(f"\n{title}")
    print(f"{'value':<15}{'crops':>7}{'errors':>8}{'error %':>9}   most common errors (true->pred)")
    for value in sorted({r[key] for r in rows}):
        print_row(value, [r for r in rows if r[key] == value], width=15)


def print_row(name, sel, width=11):
    errors = [r for r in sel if r["pred"] != r["label"]]
    common = Counter(f"{r['label']}->{r['pred']}" for r in errors).most_common(3)
    print(f"{name:<{width}}{len(sel):>7}{len(errors):>8}{100 * len(errors) / len(sel):>8.1f}%   "
          + ", ".join(f"{k} {v}" for k, v in common))


def error_sheet(errors, path, cols=8, rows_n=4, cell_w=48, cell_h=96, text_h=30):
    """Random wrong crops, sorted by facing angle. Text: true>pred (R, Y, G, B = back_side) and the angle."""
    pick = random.Random(0).sample(errors, min(cols * rows_n, len(errors)))
    pick.sort(key=lambda r: float(r["facing_deg"]))
    sheet = np.full((rows_n * (cell_h + text_h), cols * (cell_w + 4), 3), 255, np.uint8)
    for k, r in enumerate(pick):
        i, j = divmod(k, cols)
        y, x = i * (cell_h + text_h), j * (cell_w + 4)
        crop = cv2.imread(str(CROPS_DIR / r["file"]))
        sheet[y:y + cell_h, x:x + cell_w] = cv2.resize(crop, (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
        cv2.putText(sheet, f"{SHORT[r['label']]}>{SHORT[r['pred']]}", (x + 2, y + cell_h + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"{float(r['facing_deg']):.0f}deg", (x + 2, y + cell_h + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)


def main():
    rows = [r for r in csv.DictReader((CROPS_DIR / "index.csv").open()) if r["split"] == "val"]
    model = TLNet()
    model.load_state_dict(torch.load(RUN_DIR / "best.pt"))
    model.eval()
    with torch.no_grad():
        x = torch.stack([preprocess(cv2.imread(str(CROPS_DIR / r["file"]))) for r in rows])
        pred = model(x).argmax(1).numpy()
    for r, p in zip(rows, pred):
        r["pred"] = LABELS[p]

    errors = [r for r in rows if r["pred"] != r["label"]]
    print(f"Validation (Town05): {len(rows)} crops, {len(errors)} errors ({100 * len(errors) / len(rows):.1f} %)")
    numeric_table(rows, "facing_deg", ANGLE_BINS, "By facing angle (degrees; 45 to 90 is not labelled):")
    numeric_table(rows, "box_h", SIZE_BINS, "By box height (pixels):")
    category_table(rows, "weather", "By weather:")
    category_table(rows, "source", "By data source:")

    error_sheet(errors, RUN_DIR / "val_errors.png")
    print(f"\nError sheet: {RUN_DIR / 'val_errors.png'}")


if __name__ == "__main__":
    main()