"""Final test of the traffic-light classifier on the unseen test town (Town02). Run once.

Compares TLNet with a classical colour rule (HSV thresholds tuned on the training towns only).
Reports confusion matrices, a safety view of the errors, per-class recall and precision, macro F1,
results on natural crops only (real class mix), error rate per weather and crop size, CPU time per crop.

Run: python ml/tl_test_eval.py
Output: docs/tl_test_town02.csv, docs/images/tl_test_samples.png
"""

import csv
import itertools
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from tl_model import INPUT_H, INPUT_W, LABELS, TLNet, confusion, preprocess, print_confusion, scores

REPO_ROOT = Path(__file__).resolve().parent.parent
CROPS_DIR = REPO_ROOT / "data" / "tl_crops"
RUN_DIR = REPO_ROOT / "ml" / "runs" / "tl_classifier"
DOCS_DIR = REPO_ROOT / "docs"

HUE_RANGES = {"red": [(0, 10), (170, 179)], "yellow": [(15, 35)], "green": [(40, 95)]}   # OpenCV hue 0..179
GRID = {"s_min": [60, 100, 140], "v_min": [120, 160, 200], "frac_min": [0.002, 0.005, 0.01, 0.02, 0.04]}
SIZE_BINS = [10, 15, 20, 30, 1000]
SHORT = {"red": "R", "yellow": "Y", "green": "G", "back": "B"}
R, Y, G, B = range(4)


def to_hsv(crop_bgr):
    resized = cv2.resize(crop_bgr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)


def colour_rule(hsv, s_min, v_min, frac_min):
    """Classical baseline: share of bright, saturated pixels per lamp colour.
    The largest share wins if it is big enough, otherwise 'back' (no lit lamp seen)."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (s >= s_min) & (v >= v_min)
    fractions = []
    for colour in ("red", "yellow", "green"):
        in_range = np.zeros_like(lit)
        for lo, hi in HUE_RANGES[colour]:
            in_range |= (h >= lo) & (h <= hi)
        fractions.append((lit & in_range).mean(axis=(1, 2)))
    fractions = np.stack(fractions, axis=1)          # N x 3 (red, yellow, green)
    pred = fractions.argmax(axis=1)
    pred[fractions.max(axis=1) < frac_min] = B
    return pred


def safety_view(m):
    """The errors that matter for driving, from a confusion matrix (row = true, column = predicted)."""
    return {
        "red read as green": int(m[R, G]),
        "red/yellow missed (read as back)": int(m[R, B] + m[Y, B]),
        "back read as green (other road's light)": int(m[B, G]),
        "phantom red/yellow (from back or green)": int(m[B, R] + m[B, Y] + m[G, R] + m[G, Y]),
    }


def report(method, subset, y, pred):
    m = confusion(y, pred)
    recall, precision, _, macro_f1 = scores(m)
    accuracy = np.trace(m) / m.sum()
    print(f"\n{method}, {subset} ({len(y)} crops): macro F1 {macro_f1:.3f}, accuracy {accuracy:.3f}")
    print_confusion(m)
    print("recall:    " + "  ".join(f"{l} {r:.2f}" for l, r in zip(LABELS, recall)))
    print("precision: " + "  ".join(f"{l} {p:.2f}" for l, p in zip(LABELS, precision)))
    for name, n in safety_view(m).items():
        print(f"  {name:<42}{n:>4}")
    row = {"method": method, "subset": subset, "crops": len(y), "macro_f1": round(macro_f1, 4),
           "error_pct": round(100 * (1 - accuracy), 2)}
    row.update({f"recall_{l}": round(float(r), 4) for l, r in zip(LABELS, recall)})
    row.update({f"precision_{l}": round(float(p), 4) for l, p in zip(LABELS, precision)})
    row.update(safety_view(m))
    return row


def median_ms(fn, crops, n=200):
    for c in crops[:20]:
        fn(c)   # warm-up
    times = []
    for c in crops[:n]:
        t0 = time.perf_counter()
        fn(c)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def sample_sheet(test, crops, y, pred, path, cols=12, rows_n=3, cell_w=40, cell_h=80, text_h=18):
    """Test crops with the TLNet prediction: green text = correct, red text = wrong (true label after '!')."""
    rng = random.Random(0)
    wrong = [i for i in range(len(test)) if pred[i] != y[i]]
    right = [i for i in range(len(test)) if pred[i] == y[i]]
    n_wrong = min(len(wrong), 6)
    pick = rng.sample(wrong, n_wrong) + rng.sample(right, cols * rows_n - n_wrong)
    rng.shuffle(pick)
    sheet = np.full((rows_n * (cell_h + text_h), cols * (cell_w + 4), 3), 255, np.uint8)
    for k, i in enumerate(pick):
        r, c = divmod(k, cols)
        yy, xx = r * (cell_h + text_h), c * (cell_w + 4)
        sheet[yy:yy + cell_h, xx:xx + cell_w] = cv2.resize(crops[i], (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
        ok = pred[i] == y[i]
        text = SHORT[LABELS[pred[i]]] + ("" if ok else f" !{SHORT[LABELS[y[i]]]}")
        cv2.putText(sheet, text, (xx + 2, yy + cell_h + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 140, 0) if ok else (0, 0, 220), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)


def main():
    rows = list(csv.DictReader((CROPS_DIR / "index.csv").open()))
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    y_train = np.array([LABELS.index(r["label"]) for r in train])
    y_test = np.array([LABELS.index(r["label"]) for r in test])

    # Classical baseline: tune the three thresholds on the training towns only
    hsv_train = np.stack([to_hsv(cv2.imread(str(CROPS_DIR / r["file"]))) for r in train])
    best = max(itertools.product(*GRID.values()),
               key=lambda p: scores(confusion(y_train, colour_rule(hsv_train, *p)))[3])
    train_f1 = scores(confusion(y_train, colour_rule(hsv_train, *best)))[3]
    print(f"Colour rule tuned on train: s_min {best[0]}, v_min {best[1]}, frac_min {best[2]} "
          f"(train macro F1 {train_f1:.3f})")

    crops = [cv2.imread(str(CROPS_DIR / r["file"])) for r in test]
    pred_rule = colour_rule(np.stack([to_hsv(c) for c in crops]), *best)

    model = TLNet()
    model.load_state_dict(torch.load(RUN_DIR / "best.pt"))
    model.eval()
    with torch.no_grad():
        pred_net = model(torch.stack([preprocess(c) for c in crops])).argmax(1).numpy()

    print(f"\n===== Test town Town02 ({len(test)} crops), run once =====")
    natural = np.array([r["source"] == "natural" for r in test])
    csv_rows = []
    for method, pred in (("TLNet", pred_net), ("colour rule", pred_rule)):
        csv_rows.append(report(method, "all", y_test, pred))
        csv_rows.append(report(method, "natural only", y_test[natural], pred[natural]))

    print(f"\nError rate per weather (test):")
    print(f"{'weather':<14}{'crops':>7}{'TLNet':>9}{'colour rule':>13}")
    for weather in sorted({r["weather"] for r in test}):
        mask = np.array([r["weather"] == weather for r in test])
        e_net = 100 * float((pred_net[mask] != y_test[mask]).mean())
        e_rule = 100 * float((pred_rule[mask] != y_test[mask]).mean())
        print(f"{weather:<14}{mask.sum():>7}{e_net:>8.1f}%{e_rule:>12.1f}%")
        csv_rows += [{"method": "TLNet", "subset": f"weather {weather}", "crops": int(mask.sum()), "error_pct": round(e_net, 2)},
                     {"method": "colour rule", "subset": f"weather {weather}", "crops": int(mask.sum()), "error_pct": round(e_rule, 2)}]

    print(f"\nError rate per box height (test):")
    print(f"{'pixels':<14}{'crops':>7}{'TLNet':>9}{'colour rule':>13}")
    heights = np.array([float(r["box_h"]) for r in test])
    for lo, hi in zip(SIZE_BINS, SIZE_BINS[1:]):
        mask = (heights >= lo) & (heights < hi)
        e_net = 100 * float((pred_net[mask] != y_test[mask]).mean())
        e_rule = 100 * float((pred_rule[mask] != y_test[mask]).mean())
        print(f"{f'{lo}-{hi}':<14}{mask.sum():>7}{e_net:>8.1f}%{e_rule:>12.1f}%")
        csv_rows += [{"method": "TLNet", "subset": f"box_h {lo}-{hi}", "crops": int(mask.sum()), "error_pct": round(e_net, 2)},
                     {"method": "colour rule", "subset": f"box_h {lo}-{hi}", "crops": int(mask.sum()), "error_pct": round(e_rule, 2)}]

    with torch.no_grad():
        ms_net = median_ms(lambda c: model(preprocess(c).unsqueeze(0)).argmax(1), crops)
    ms_rule = median_ms(lambda c: colour_rule(to_hsv(c)[None], *best), crops)
    print(f"\nCPU time per crop (one crop at a time, median of 200): TLNet {ms_net:.2f} ms, colour rule {ms_rule:.2f} ms "
          f"({torch.get_num_threads()} threads)")
    csv_rows += [{"method": "TLNet", "subset": "cpu_ms_per_crop", "crops": 200, "error_pct": "", "macro_f1": round(ms_net, 3)},
                 {"method": "colour rule", "subset": "cpu_ms_per_crop", "crops": 200, "error_pct": "", "macro_f1": round(ms_rule, 3)}]

    fields = list(csv_rows[0])
    with (DOCS_DIR / "tl_test_town02.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(csv_rows)
    sample_sheet(test, crops, y_test, pred_net, DOCS_DIR / "images" / "tl_test_samples.png")
    print(f"\nWrote {DOCS_DIR / 'tl_test_town02.csv'} and {DOCS_DIR / 'images' / 'tl_test_samples.png'}")


if __name__ == "__main__":
    main()