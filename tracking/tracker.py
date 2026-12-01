"""Multi-object tracker written from scratch (numpy + scipy).

Kalman filter per object + Hungarian matching on box overlap (the SORT idea), with an optional
second matching round that lets unmatched tracks take low-confidence boxes (the ByteTrack idea).
Box state: centre x, centre y, width, height and their velocities (constant-velocity model, 1 step = 1 frame).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    """Overlap (intersection over union) between every box in a (N x 4) and b (M x 4); boxes x1, y1, x2, y2."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(iou, min_iou):
    """Best one-to-one pairs overall (Hungarian algorithm), keeping only pairs with IoU >= min_iou.
    Returns pairs (row, col), unmatched rows, unmatched columns."""
    n_rows, n_cols = iou.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))
    rows, cols = linear_sum_assignment(-iou)
    pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= min_iou]
    used_r, used_c = {r for r, _ in pairs}, {c for _, c in pairs}
    return pairs, [r for r in range(n_rows) if r not in used_r], [c for c in range(n_cols) if c not in used_c]


def box_to_z(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], float)


def z_to_box(z):
    cx, cy, w, h = z[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanBox:
    """Constant-velocity Kalman filter for one box. Noise grows with box height
    (near objects are big and move more pixels per frame), as in DeepSORT."""
    POS_STD = 1 / 20    # position noise, as share of box height
    VEL_STD = 1 / 160   # velocity noise per frame, as share of box height

    def __init__(self, box):
        z = box_to_z(box)
        self.x = np.r_[z, np.zeros(4)]                       # state: cx, cy, w, h, vcx, vcy, vw, vh
        h = z[3]
        self.P = np.diag(np.r_[[2 * self.POS_STD * h] * 4, [10 * self.VEL_STD * h] * 4]) ** 2
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)                           # position += velocity (1 frame)
        self.H = np.eye(4, 8)                                # we measure position and size only

    def predict(self):
        h = self.x[3]
        Q = np.diag(np.r_[[self.POS_STD * h] * 4, [self.VEL_STD * h] * 4]) ** 2
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + Q
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)           # width and height stay positive
        return z_to_box(self.x)

    def update(self, box):
        z = box_to_z(box)
        R = np.diag([self.POS_STD * z[3]] * 4) ** 2
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)             # Kalman gain: how much to trust the box
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

    @property
    def box(self):
        return z_to_box(self.x)


class Track:
    def __init__(self, track_id, det, use_kalman):
        self.id = track_id
        self.kf = KalmanBox(det["box"]) if use_kalman else None
        self.last_box = np.array(det["box"], float)
        self.class_votes = {det["class"]: 1}
        self.hits = 1
        self.unseen = 0
        self.matched_now = True

    def predict(self):
        return self.kf.predict() if self.kf else self.last_box

    def update(self, det):
        if self.kf:
            self.kf.update(det["box"])
        self.last_box = np.array(det["box"], float)
        self.class_votes[det["class"]] = self.class_votes.get(det["class"], 0) + 1
        self.hits += 1
        self.unseen = 0
        self.matched_now = True

    @property
    def box(self):
        return self.kf.box if self.kf else self.last_box

    @property
    def cls(self):
        return max(self.class_votes, key=self.class_votes.get)   # majority vote over the track's life


class Tracker:
    """use_kalman=False: plain IoU tracker (matches to the last box). use_low=False: SORT-style, one round."""

    def __init__(self, use_kalman=True, use_low=True, high_conf=0.5, low_conf=0.1,
                 min_iou=0.3, min_iou_low=0.5, max_age=10, n_init=2):
        self.use_kalman, self.use_low = use_kalman, use_low
        self.high_conf, self.low_conf = high_conf, low_conf
        self.min_iou, self.min_iou_low = min_iou, min_iou_low
        self.max_age, self.n_init = max_age, n_init
        self.tracks, self.next_id = [], 1

    def step(self, dets):
        """One frame. dets: list of {"box", "conf", "class"}.
        Returns the confirmed tracks seen in this frame as (track id, box, class)."""
        for t in self.tracks:
            t.matched_now = False
        predicted = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)
        high = [d for d in dets if d["conf"] >= self.high_conf]
        low = [d for d in dets if self.low_conf <= d["conf"] < self.high_conf] if self.use_low else []

        # Round 1: confident boxes against all tracks
        pairs, free_tracks, free_high = match(iou_matrix(predicted, [d["box"] for d in high]), self.min_iou)
        for ti, di in pairs:
            self.tracks[ti].update(high[di])
        # Round 2: tracks still without a box may take a low-confidence box that overlaps well
        if low and free_tracks:
            pairs_low, _, _ = match(iou_matrix(predicted[free_tracks], [d["box"] for d in low]), self.min_iou_low)
            for k, di in pairs_low:
                self.tracks[free_tracks[k]].update(low[di])
        # New tracks only from confident boxes
        for di in free_high:
            self.tracks.append(Track(self.next_id, high[di], self.use_kalman))
            self.next_id += 1

        for t in self.tracks:
            if not t.matched_now:
                t.unseen += 1
        self.tracks = [t for t in self.tracks if t.unseen <= self.max_age]
        return [(t.id, t.box.copy(), t.cls) for t in self.tracks if t.matched_now and t.hits >= self.n_init]