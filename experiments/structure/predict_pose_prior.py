"""Predict bounded contour corrections from training shapes and generated poses only."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import ERRORS, answers, parse_output
from scipy.spatial.distance import cdist
from seam_fragments import signature

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_deleted_gathers as prev
from sewable.core.pattern import _euler_xyz_matrix

STUDY = "predict_pose_prior"
SPEC = Path("docs/pose-prior.md")
ARMS = ("geometry", "program")
MODES = ("shape", "pose", "shift")


def features(u):
    v = np.asarray(u["verts"], float)
    t = np.asarray(u["place"], float)
    r = _euler_xyz_matrix(t[3:])
    m = v.mean(axis=0)
    return v - m, np.r_[0.1 * (r[:, :2] @ m + t[:3]), 10 * r[:, 2]]


def library(it):
    bins = defaultdict(list)
    for i, name, g in it:
        for j, u in enumerate(g["panels"]):
            a, x = features(u)
            bins[len(a)].append((i, j, a, x))
    out = {}
    for n, seq in bins.items():
        if len(seq) < 5:
            continue
        i, j, a, x = map(np.asarray, zip(*seq, strict=True))
        out[n] = (np.column_stack([i, j]), a, a.reshape(len(a), -1) / np.sqrt(n), x)
    return out


def nearest(d):
    z = np.partition(d, 4)[4]
    ids = np.r_[np.flatnonzero(d < z), np.flatnonzero(d == z)][:5]
    if len(ids) != 5:
        raise ValueError("Invalid distances")
    return np.sort(ids)


def shrink(v, target):
    delta = (target - v) * 0.5
    cap = np.abs(delta).sum(axis=1).max()
    return delta * (3 / max(3, cap))


def predict(text, arm, bank):
    try:
        p = parse_output(text, arm)[0]
    except ERRORS as e:
        return {"invalid": str(e)}
    panels = json.loads(text)["panels"]
    data = [features(u) for u in panels]
    out = {m: {} for m in MODES}
    for j, u in enumerate(panels):
        k = u["name"]
        v, x = data[j]
        n = len(v)
        if not np.allclose(p.panels[k].vertices, u["verts"], atol=1e-6, rtol=0):
            raise ValueError("Coordinate change")
        if n not in bank:
            continue
        ids, a, h, y = bank[n]
        d = cdist((v.reshape(1, -1) / np.sqrt(n)), h, "sqeuclidean")[0]
        for m, t in zip(MODES, (None, x, data[j - 1][1]), strict=True):
            idx = nearest(d if t is None else d + cdist(t[None], y, "sqeuclidean")[0])
            b = shrink(v, a[idx].mean(axis=0))
            if (
                not np.allclose(b.sum(axis=0), 0, atol=1e-7)
                or np.abs(b).sum(axis=1).max() > 3.000001
            ):
                raise ValueError("Motion")
            out[m][k] = {"neighbors": ids[idx].tolist(), "delta": b.tolist()}
    return out


def run(root, paired, validation, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    train = digest(paired / "geometry.train.jsonl")
    if read(paired / "paired.json")["train"]["geometry"]["sha256"] != train:
        raise ValueError("Training data")
    _, texts, seal = answers(paired, validation, False)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "validation": seal,
        "train": train,
        "paired": digest(paired / "paired.json"),
        "reader": digest(Path(prev.model.base.__file__)),
        "helpers": signature(("project_stitch_addresses", "score_stitch_program")),
        "core": digest(Path("sewable/core/pattern.py")),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    bank = library(prev.model.base.rows(paired, "geometry", 0, 10000))
    print(len(bank), sum(len(t[0]) for t in bank.values()), flush=True)
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **{k: predict(texts[k][i - 1], k, bank) for k in ARMS},
            }
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different prediction")
            files[f.name] = digest(f)
            if i % 100 == 0:
                print(i, flush=True)
        if not published:
            finish(out, part, files)
        base.check(out, part)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "validation"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
