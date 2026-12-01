"""Train TLNet on traffic-light crops (red, yellow, green, back_side).

Data: data/tl_crops (made by carla_tools/extract_tl_crops.py).
Train towns for training, validation town (Town05) picks the best epoch. The test town is NOT used here.

Run: python ml/train_tl_classifier.py
Output: ml/runs/tl_classifier/best.pt and history.csv
"""

import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tl_model import INPUT_H, INPUT_W, LABELS, TLNet, confusion, preprocess, print_confusion, scores

REPO_ROOT = Path(__file__).resolve().parent.parent
CROPS_DIR = REPO_ROOT / "data" / "tl_crops"
OUT_DIR = REPO_ROOT / "ml" / "runs" / "tl_classifier"

EPOCHS = 30
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 0


def load(rows, split):
    """All crops of one split as one tensor (N x 3 x 64 x 32) plus label numbers. Small enough for memory."""
    rows = [r for r in rows if r["split"] == split]
    x = torch.stack([preprocess(cv2.imread(str(CROPS_DIR / r["file"]))) for r in rows])
    y = torch.tensor([LABELS.index(r["label"]) for r in rows])
    return x, y


def augment(x):
    """Random changes that keep the label: brightness, contrast, left-right mirror, small shift.
    No vertical flip (red is on top: lamp order is information) and no colour change (colour is the signal)."""
    n = x.shape[0]
    brightness = (torch.rand(n, 1, 1, 1) - 0.5) * 0.4      # -0.2 .. +0.2
    contrast = 1 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.6     # 0.7 .. 1.3
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean + brightness).clamp(0, 1)
    flip = torch.rand(n) < 0.5
    x[flip] = x[flip].flip(3)
    padded = F.pad(x, (2, 2, 2, 2), mode="replicate")
    dx, dy = random.randint(0, 4), random.randint(0, 4)     # shift by up to 2 px in each direction
    return padded[:, :, dy:dy + INPUT_H, dx:dx + INPUT_W]


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 512]).argmax(1) for i in range(0, len(x), 512)]).numpy()


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader((CROPS_DIR / "index.csv").open()))
    x_train, y_train = load(rows, "train")
    x_val, y_val = load(rows, "val")
    counts = torch.bincount(y_train, minlength=len(LABELS)).float()
    weights = counts.sum() / (len(LABELS) * counts)   # rare classes count more in the loss
    print(f"Train {len(y_train)} crops, val {len(y_val)} crops")
    print("Train per class: " + ", ".join(f"{l} {int(c)}" for l, c in zip(LABELS, counts)))
    print("Class weights:   " + ", ".join(f"{l} {w:.2f}" for l, w in zip(LABELS, weights)))

    model = TLNet()
    print(f"TLNet parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)   # learning rate slowly to 0
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best_f1, best_epoch, history = -1.0, 0, []
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(y_train))
        loss_sum = 0.0
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            loss = loss_fn(model(augment(x_train[idx].clone())), y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        scheduler.step()

        recall, _, _, macro_f1 = scores(confusion(y_val.numpy(), predict(model, x_val)))
        train_loss = loss_sum / len(order)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_macro_f1": round(macro_f1, 4),
                        **{f"val_recall_{l}": round(float(r), 4) for l, r in zip(LABELS, recall)}})
        mark = ""
        if macro_f1 > best_f1:
            best_f1, best_epoch = macro_f1, epoch
            torch.save(model.state_dict(), OUT_DIR / "best.pt")
            mark = "  <- best"
        print(f"epoch {epoch:2d}  loss {train_loss:.3f}  val macro F1 {macro_f1:.3f}  recall "
              + " ".join(f"{l} {r:.2f}" for l, r in zip(LABELS, recall)) + mark, flush=True)

    with (OUT_DIR / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    print(f"\nTraining time {time.time() - start:.0f} s. Best epoch {best_epoch}, val macro F1 {best_f1:.3f}")
    model.load_state_dict(torch.load(OUT_DIR / "best.pt"))
    m = confusion(y_val.numpy(), predict(model, x_val))
    print("\nValidation (Town05), best epoch:")
    print_confusion(m)
    print(f"\nSaved {OUT_DIR / 'best.pt'} and history.csv")


if __name__ == "__main__":
    main()