"""TLNet: a small CNN that reads the state of a traffic-light crop, plus shared helpers.

Used by training (ml/train_tl_classifier.py) and evaluation, so preprocessing is identical everywhere.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn

LABELS = ["red", "yellow", "green", "back_side"]
INPUT_W, INPUT_H = 32, 64   # traffic lights are tall: 32 wide x 64 high


def preprocess(crop_bgr):
    """BGR crop of any size -> float tensor 3 x 64 x 32 with values 0..1 (channel order stays BGR)."""
    resized = cv2.resize(crop_bgr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0


def conv_block(c_in, c_out):
    """3x3 convolution, normalisation, ReLU, then halve width and height."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class TLNet(nn.Module):
    """4 conv blocks (16, 32, 64, 128 channels), global average, 4 class scores. About 98k parameters."""

    def __init__(self, num_classes=len(LABELS)):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x - 0.5))   # centre the input around 0


def confusion(y_true, y_pred, n=len(LABELS)):
    """Confusion matrix: row = true class, column = predicted class."""
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return m


def scores(m):
    """Per-class recall, precision, F1, and macro F1 (plain average over the classes)."""
    tp = np.diag(m).astype(float)
    recall = tp / np.maximum(m.sum(axis=1), 1)
    precision = tp / np.maximum(m.sum(axis=0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return recall, precision, f1, float(f1.mean())


def print_confusion(m):
    print(f"{'true/pred':<11}" + "".join(f"{label:>11}" for label in LABELS))
    for i, label in enumerate(LABELS):
        print(f"{label:<11}" + "".join(f"{v:>11}" for v in m[i]))