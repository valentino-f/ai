from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

IMG_EXT = (".bmp", ".png", ".jpg", ".jpeg", ".gif", ".tif", ".tiff")


def euclidean_dist(a, b):
    """l2 = ( sum (a_k − b_k)^2 )^(1/2)"""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.dot(d, d)))


def manhattan_dist(a, b):
    """l1 = sum |a_k − b_k|"""
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).sum())


def chebyshev_dist(a, b):
    """linf = max |a_k − b_k|"""
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())


DISTANCES = {
    "euclid": ("ЕВКЛІДА l2", euclidean_dist),
    "cheb": ("ЧЕБИШЕВА l1", chebyshev_dist),
    "manh": ("МАНХЕТТЕНА li", manhattan_dist),
}


def point_to_class(p, members, dist=euclidean_dist):
    """D(P, X0) = inf d(P, M), M ∈ X0"""
    return min(dist(p, m) for m in members)


def class_to_class(a_members, b_members, dist=euclidean_dist):
    """D(X1, X2) = inf d(P, M), P ∈ X1, M ∈ X2"""
    return min(dist(p, m) for p in a_members for m in b_members)


# Вектор ознак зображення
@dataclass
class Features:
    counts: np.ndarray # rows|cols
    mask: np.ndarray # bool
    ink: str # dark|light
    bbox: tuple | None
    size: tuple
    total: int

    @property
    def vector(self):
        return self.counts.ravel()


def load_image(path):
    img = Image.open(path)
    img.load()
    return img.convert("RGB")


def ink_mask(img, ink="auto", threshold=128):
    gray = np.asarray(img.convert("L"))
    dark = gray < threshold
    use_dark = (dark.mean() <= 0.5) if ink == "auto" else (ink == "dark")
    return (dark if use_dark else ~dark), ("dark" if use_dark else "light")


def _edges(n, parts):
    return np.round(np.linspace(0, n, parts + 1)).astype(int)


def extract_features(img, cols=4, rows=5, ink="auto", crop=True):
    mask, ink_name = ink_mask(img, ink)
    h, w = mask.shape
    bbox = (0, 0, w, h)
    if crop:
        ys = np.flatnonzero(mask.any(axis=1))
        xs = np.flatnonzero(mask.any(axis=0))
        bbox = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1) if len(ys) else None
    if bbox is None:
        return Features(np.zeros((rows, cols), int), mask, ink_name, None, (w, h), 0)

    x1, y1, x2, y2 = bbox
    sub = mask[y1:y2, x1:x2]
    S = np.zeros((sub.shape[0] + 1, sub.shape[1] + 1), dtype=np.int64)
    S[1:, 1:] = sub.cumsum(0).cumsum(1)
    ye, xe = _edges(sub.shape[0], rows), _edges(sub.shape[1], cols)
    counts = (S[ye[1:, None], xe[None, 1:]] - S[ye[:-1, None], xe[None, 1:]]
              - S[ye[1:, None], xe[None, :-1]] + S[ye[:-1, None], xe[None, :-1]])
    return Features(counts.astype(int), mask, ink_name, bbox, (w, h), int(sub.sum()))


NORMS = {
    "sum": "ЗА СУМОЮ",
    "max": "ЗА МАКСИМУМОМ",
    "l2": "ЕВКЛІДОВА",
}


def normalize(vec, mode="sum"):
    v = np.asarray(vec, float)
    if mode == "max":
        d = v.max() if v.size else 0.0
    elif mode == "l2":
        d = float(np.sqrt((v ** 2).sum()))
    else:
        d = v.sum()
    return v / d if d > 0 else np.zeros_like(v)


class ClusterStats:

    def __init__(self, label, dim):
        self.label = label
        self.n = 0
        self.mean = np.zeros(dim)
        self._m2 = np.zeros(dim)
        self.lo = np.full(dim, np.inf)
        self.hi = np.full(dim, -np.inf)
        self.members = []

    def add(self, v):
        v = np.asarray(v, float)
        self.n += 1
        delta = v - self.mean
        self.mean += delta / self.n # algor velforda
        self._m2 += delta * (v - self.mean)
        self.lo = np.minimum(self.lo, v)
        self.hi = np.maximum(self.hi, v)
        self.members.append(v.copy())

    @property
    def std(self):
        return np.sqrt(self._m2 / self.n) if self.n else np.zeros_like(self.mean)

    @property
    def spread(self):
        # seredne skv
        return float(self.std.mean())

    @property
    def width(self):
        return float((self.hi - self.lo).mean()) if self.n else 0.0


@dataclass
class Decision:
    method: str # center | ortho
    winner: str | None
    scores: dict # мітка
    margin: float = 0.0 # 0..1
    inside: dict = field(default_factory=dict) # ortho
    viol: dict = field(default_factory=dict) # ortho
    note: str = ""


def _decide(method, scores, tie=None, **kw):
    if not scores:
        return Decision(method, None, {}, note="НЕМАЄ КЛАСІВ")
    tie = tie or {}
    order = sorted(scores, key=lambda l: (scores[l], tie.get(l, 0.0)))
    best = order[0]
    margin = 1.0
    if len(order) > 1:
        s1, s2 = scores[best], scores[order[1]]
        margin = (s2 - s1) / (s2 + s1) if (s1 + s2) > 0 else 0.0
    return Decision(method, best, scores, margin, **kw)


def classify_by_centers(vec, centers, dist="euclid"):
    fn = DISTANCES[dist][1]
    return _decide("center", {l: fn(vec, c) for l, c in centers.items()})


def classify_by_regions(vec, clusters, dist="euclid"):
    vec = np.asarray(vec, float)
    fn = DISTANCES[dist][1]
    scores, inside, viol, tie = {}, {}, {}, {}
    for lbl, c in clusters.items():
        out = np.clip(c.lo - vec, 0, None) + np.clip(vec - c.hi, 0, None)
        k = int((out > 1e-12).sum())
        ex = float(out.sum())
        scores[lbl] = k + ex / (1.0 + ex)
        viol[lbl], inside[lbl] = k, k == 0
        tie[lbl] = fn(vec, c.mean)
    d = _decide("ortho", scores, tie, inside=inside, viol=viol)
    ins = [l for l in scores if inside[l]]
    if len(ins) == 1:
        d.margin, d.note = 1.0, "УСЕРЕДИНІ ОБЛАСТІ"
    elif len(ins) > 1:
        d.margin, d.note = 0.0, f"НЕОДНОЗНАЧНО: {len(ins)} ОБЛАСТІ"
    else:
        d.note = "ЗА МІНІМУМОМ ПОРУШЕНЬ"
    return d


class AdaptiveClassifier:
    def __init__(self):
        self.clusters: dict[str, ClusterStats] = {}

    def reset(self):
        self.clusters.clear()

    def learn(self, label, vec):
        vec = np.asarray(vec, float)
        if label not in self.clusters:
            self.clusters[label] = ClusterStats(label, vec.size)
        self.clusters[label].add(vec)
        return self.clusters[label]

    def centers(self):
        return {l: c.mean for l, c in self.clusters.items() if c.n}

    def classify(self, vec, method="center", dist="euclid"):
        if not self.clusters:
            return Decision(method, None, {}, note="МОДЕЛЬ НЕ НАВЧЕНА")
        if method == "ortho":
            return classify_by_regions(vec, self.clusters, dist)
        return classify_by_centers(vec, self.centers(), dist)


# datas, rsa
def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def class_label(dirname):
    return re.sub(r"^class[_\- ]*", "", dirname, flags=re.I).strip() or dirname


def scan_dataset(root, depth=2):
    found = {}

    def walk(path, d):
        try:
            names = sorted(os.listdir(path), key=natural_key)
        except OSError:
            return
        files = [os.path.join(path, n) for n in names
                 if n.lower().endswith(IMG_EXT) and os.path.isfile(os.path.join(path, n))]
        if files:
            found.setdefault(class_label(os.path.basename(path)), []).extend(files)
        if d < depth:
            for n in names:
                p = os.path.join(path, n)
                if os.path.isdir(p) and n != "__pycache__":
                    walk(p, d + 1)

    walk(root, 0)
    return dict(sorted(found.items(), key=lambda kv: natural_key(kv[0])))


def pca_basis(X):
    X = np.asarray(X, float)
    mu = X.mean(axis=0)
    comps = np.zeros((2, X.shape[1]))
    if len(X) >= 2:
        _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
        comps[:min(2, len(vt))] = vt[:2]
    return mu, comps


def pca_project(P, mu, comps):
    return (np.asarray(P, float) - mu) @ comps.T


def save_vector(out_dir, name, cols, rows, abs_v, norm_v, norm_mode, label=None):
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(name))[0] or "image"
    jpath = os.path.join(out_dir, f"{stem}_vector.json")
    data = {"image": name, "class": label, "grid": {"cols": cols, "rows": rows},
            "normalization": norm_mode,
            "absolute": [int(x) for x in abs_v],
            "normalized": [round(float(x), 6) for x in norm_v]}
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    cpath = os.path.join(out_dir, "vectors.csv")
    new = not os.path.exists(cpath)
    with open(cpath, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        if new:
            w.writerow(["image", "class", "grid", "norm"]
                       + [f"abs{i + 1}" for i in range(len(abs_v))]
                       + [f"n{i + 1}" for i in range(len(norm_v))])
        w.writerow([name, label or "", f"{cols}x{rows}", norm_mode]
                   + [int(x) for x in abs_v] + [round(float(x), 6) for x in norm_v])
    return jpath


def save_model(out_dir, clf, samples, cols, rows, norm_mode):
    os.makedirs(out_dir, exist_ok=True)
    model = {"grid": {"cols": cols, "rows": rows}, "normalization": norm_mode, "clusters": {}}
    for l, c in clf.clusters.items():
        model["clusters"][l] = {"n": c.n,
                                "center": [round(float(x), 6) for x in c.mean],
                                "min": [round(float(x), 6) for x in c.lo],
                                "max": [round(float(x), 6) for x in c.hi],
                                "std": [round(float(x), 6) for x in c.std]}
    mpath = os.path.join(out_dir, "model.json")
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(model, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "training_vectors.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        for s in samples:
            w.writerow([s.name, s.label] + [int(x) for x in s.abs_v]
                       + [round(float(x), 6) for x in s.norm_v])
    return mpath
