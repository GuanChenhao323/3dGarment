"""Leave one fabric out on the photographed knots in Kolosnichenko et al., 2023, Fig. 5."""

import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from scipy.ndimage import gaussian_filter

DIGEST = "6a3aa1365a944b7a33cf6b5b60e937e029e84afaa906a8363b01f3925f290922"
# Page bounds (points), each complete three-photograph row. Captions lie outside.
ROWS = [
    (5, 331, 263, 552, 360),
    (5, 332, 384, 552, 481),
    (5, 332, 498, 552, 595),
    (5, 332, 612, 552, 709),
    (6, 75, 57, 300, 156),
    (6, 77, 179, 299, 277),
    (6, 80, 300, 300, 398),
    (6, 84, 420, 300, 519),
    (6, 80, 539, 300, 638),
]


def descriptors(gray):
    a = np.log(
        0.03
        + np.asarray(gray.resize((64, 40), Image.Resampling.BOX), dtype=float) / 255
    )
    a -= np.median(a)
    values = []
    for sigma in (1.0, 2.8):
        b = gaussian_filter(a, sigma)
        values.extend(
            [
                abs(np.diff(b, axis=1)).mean(),
                abs(np.diff(b, axis=0)).mean(),
                np.std(b.mean(axis=0)),
            ]
        )
    return np.log(np.asarray(values) + 1e-6)


def samples(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected source edition")
    values = {"fabric": [], "mannequin": []}
    with pymupdf.open(path) as d:
        for pi, left, top, right, bottom in ROWS:
            width = (right - left) / 3
            for region, (y0, y1) in (
                ("fabric", (0.40, 0.63)),
                ("mannequin", (0.02, 0.19)),
            ):
                feats = []
                for j in range(3):
                    box = pymupdf.Rect(
                        left + (j + 0.27) * width,
                        top + y0 * (bottom - top),
                        left + (j + 0.73) * width,
                        top + y1 * (bottom - top),
                    )
                    img = (
                        d[pi]
                        .get_pixmap(
                            matrix=pymupdf.Matrix(2, 2),
                            clip=box,
                            colorspace=pymupdf.csGRAY,
                        )
                        .pil_image()
                    )
                    feats.append(descriptors(img))
                values[region].append(feats)
    return {k: np.asarray(v) for k, v in values.items()}


def margins_from(train, query):
    scale = train.reshape(-1, train.shape[-1]).std(axis=0)
    dist = np.sum(
        ((query[:, None, :] - train.mean(axis=0)[None, :, :]) / np.maximum(scale, 1e-9))
        ** 2,
        axis=-1,
    )
    return np.array([dist[0, 1] - dist[0, 0], dist[1, 0] - dist[1, 1]])


def scores(x, calibrated, flips):
    examples = x[:, 1:].copy()
    if calibrated:
        examples -= x[:, :1]
    flipped = np.asarray(flips, dtype=bool)
    examples[flipped] = examples[flipped, ::-1]
    for i in range(len(examples)):
        train = examples[np.arange(len(examples)) != i]
        yield i + 1, margins_from(train, examples[i])


def external(train_path, guide):
    if (
        hashlib.sha256(guide.read_bytes()).hexdigest()
        != "dab89789750dd95b3f001d4c394be62fe8cc49511880f2e2e375b5eaae54be06"
    ):
        raise ValueError("Unexpected gathering guide edition")
    training = samples(train_path)["fabric"]
    # Finished fabric extents on page 2 in PDF points. Keep all label pixels outside.
    boxes = [(395, 363, 564, 410), (399, 424, 560, 479), (405, 491, 552, 552)]
    with pymupdf.open(guide) as d:
        for mode in ("relative", "common_size"):
            features = []
            for x0, y0, x1, y1 in boxes:
                w, h = x1 - x0, y1 - y0
                dx = 0.46 * (
                    w if mode == "relative" else min(b[2] - b[0] for b in boxes)
                )
                dy = 0.23 * (
                    h if mode == "relative" else min(b[3] - b[1] for b in boxes)
                )
                cx, cy = (x1 + x0) / 2, y0 + 0.515 * h
                r = pymupdf.Rect(cx - dx / 2, cy - dy / 2, cx + dx / 2, cy + dy / 2)
                features.append(
                    descriptors(
                        d[1]
                        .get_pixmap(
                            matrix=pymupdf.Matrix(2, 2),
                            clip=r,
                            colorspace=pymupdf.csGRAY,
                        )
                        .pil_image()
                    )
                )
            test = np.array(features)
            for cal in (False, True):
                tr = training[:, 1:] - training[:, :1] if cal else training[:, 1:]
                q = test[1:] - test[:1] if cal else test[1:]
                m = margins_from(tr, q)
                yield {
                    "crop": mode,
                    "calibrated": int(cal),
                    "medium_margin": m[0],
                    "high_margin": m[1],
                    "independent_hits": int(sum(m > 1e-10)),
                    "pair_hit": int(m.sum() > 1e-10),
                    "pair_tie": int(abs(m.sum()) <= 1e-10),
                }


def run(path):
    for region, x in samples(path).items():
        for cal in (False, True):
            obs = list(scores(x, cal, [False] * len(x)))
            correct = sum(float(m.sum()) > 1e-10 for _, m in obs)
            null = [
                sum(float(m.sum()) > 1e-10 for _, m in scores(x, cal, f))
                for f in product((False, True), repeat=len(x))
            ]
            for i, m in obs:
                yield {
                    "region": region,
                    "calibrated": int(cal),
                    "fabric": i,
                    "medium_margin": m[0],
                    "high_margin": m[1],
                    "independent_hits": int(sum(m > 1e-10)),
                    "independent_ties": int(sum(abs(m) <= 1e-10)),
                    "pair_hit": int(m.sum() > 1e-10),
                    "pair_tie": int(abs(m.sum()) <= 1e-10),
                    "permutation_p": sum(n >= correct for n in null) / len(null),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--guide", type=Path)
    a = p.parse_args()
    rows = list(external(a.source, a.guide) if a.guide else run(a.source))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
