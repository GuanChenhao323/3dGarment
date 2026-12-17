"""Predict assignment sensitivity from two drawings of the same generated topology."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from scipy.spatial.distance import pdist
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.eval.metrics import panel_outline, polygon_centroid, resample_closed
from sewable.gen.stitch_program import compact

PLAN = Path("docs/panel-identity.md")
DRAWINGS = {"contour_covariance": "contour_covariance", "stronger": "draw_stronger"}
LOCK = {
    "contour_covariance": "4e12a133ede3b92853dc57afa48156dd90a203a68e8a60f663f48fb923acbdda",
    "stronger": "34ea4abc208b00a849698bb8a24075e955e2cfe9b3800e55b242245cdc82ae99",
}
THETA = np.arange(16) * np.pi / 16
AXES = np.stack((np.cos(THETA), np.sin(THETA)))


def descriptor(poly):
    samples = resample_closed(poly - polygon_centroid(poly), min_n=128, max_n=128)
    if samples.shape == (1, 2):
        samples = np.repeat(samples, 128, axis=0)
    if samples.shape != (128, 2) or not np.isfinite(samples).all():
        raise ValueError("Invalid outline")
    f = np.sort(samples @ AXES, axis=0)
    return f.ravel() / np.sqrt(f.size)


def risk(a, b):
    if a.shape != b.shape or a.ndim != 2 or not len(a) or not np.isfinite([a, b]).all():
        raise ValueError("Missing or incompatible descriptors")
    u = b - a
    relative = float(np.max(pdist(u) / np.maximum(6, pdist(a)), initial=0.0))
    return {
        "count": len(a),
        "motion": float(np.linalg.norm(u, axis=1).max()),
        "relative": relative,
        "alarm": int(relative >= 0.5),
    }


def predict(c, b):
    old = c["drawings"]["no_ease"]
    new = b["drawing"]
    if not (old["status"] == new["status"] == "ok"):
        raise ValueError("Missing proposal")
    x, y = (q["geometry"] for q in (old, new))
    if x["stitches"] != y["stitches"] or any(
        {k: v for k, v in p.items() if k != "verts"}
        != {k: v for k, v in q.items() if k != "verts"}
        or len(p["verts"]) != len(q["verts"])
        for p, q in zip(x["panels"], y["panels"], strict=True)
    ):
        raise ValueError("Different panel plan")
    f = []
    for obj in (x, y):
        p = parse_output(compact(obj), "geometry")[0]
        f.append(
            np.stack(
                [descriptor(panel_outline(p.panels[k["name"]])) for k in obj["panels"]]
            )
        )
    return risk(*f)


def decisions(rows):
    ranks = {x["rank"] for x in rows}
    if len(ranks) != len(rows):
        raise ValueError("Repeated rank")
    flags = {x["rank"] for x in rows if x["alarm"]}
    out = {"no_ease": ranks, "strong": set(), "relative": flags}
    for field in ("motion", "count"):
        ordered = sorted(
            rows,
            key=lambda x: (
                -x[field],
                sha256(f"identity:{x['rank']}".encode()).digest(),
            ),
        )
        out[field] = {x["rank"] for x in ordered[: len(flags)]}
    return out


def run(root, first):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in DRAWINGS.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    if (
        h != LOCK
        or src["stronger"][0]["sources"]["contour_covariance"]
        != h["contour_covariance"]
    ):
        raise ValueError("Changed input")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "helpers": {**src["stronger"][0]["helpers"], **signature(DRAWINGS.values())},
        "sources": h,
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        c, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if b["input"]["contour_covariance"] != sig["contour_covariance"]:
            raise ValueError("Mismatched row")
        rows.append({"rank": i, "input": sig, **predict(c, b)})
    seal(root / "panel_identity", meta, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
