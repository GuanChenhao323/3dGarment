"""Aggregate only sealed simultaneous-closure grades and compare against the address audit."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_simultaneous import ARMS
from grade_simultaneous import EXTRA, FIELDS, VERSIONS
from predict_stitch_program import digest, record_json
from seam_fragments import signature

COMPARE = (
    "verified",
    "exact_verified",
    "t2",
    "complete",
    "self_verified",
    "draft_pass",
    "self_pass",
    "t1_fail",
    "pinned_over",
    "nonmodal_hit",
    "iou_ppm",
    "f1_ppm",
)
CONTRASTS = [("joint_" + m, "two_" + m) for m in ARMS] + [
    ("joint_separate", "joint_equal"),
    ("joint_coupled", "joint_measured"),
]


def compare(a, b):
    if a["generation_rejected"] != b["rejected"]:
        raise ValueError("Rejection drift")
    if b["rejected"]:
        return
    if (
        a["requests"] != b["requests"]
        or a["pinned"] != b["pinned"]
        or a["shift_um"] != b["shift_um"]
        or a["draft_bad"] != sum(b["draft"]["own"])
        or a["final_bad"] != sum(b["final"]["own"])
        or a["pinned_over"] != sum(b["final"]["ref"])
        or a["stalled"] != b["stalled"]
    ):
        raise ValueError("Changed pinned or predicted counts")


def tables(rows):
    scores = []
    pairs = []
    for tag in ("all", "unseen"):
        g = [r["scores"] for r in rows if tag == "all" or r["unseen"]]
        if not g:
            continue
        n = len(g)
        for k in g[0]:
            counts = {f: sum(r[k][f] for r in g) for f in FIELDS + EXTRA}
            for f in ("iou_ppm", "f1_ppm"):
                counts[f] = round(counts[f] / n)
            for f in ("shift_um", "chord_um"):
                counts[f] = round(counts[f] / max(1, n - counts["generation_rejected"]))
            scores.append(dict(support=tag, method=k, n=n, **counts))
        # Each row is a design, including failures. One shared set of bootstrap draws.
        rng = np.random.default_rng(1212)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
        for a, b in CONTRASTS:
            diff = np.array([[r[a][f] - r[b][f] for f in COMPARE] for r in g], float)
            scale = np.array([1 if f.endswith("_ppm") else 1000000 for f in COMPARE])
            vals = diff * scale
            bounds = np.quantile(weights @ vals / n, [0.025, 0.975], axis=0)
            for j, f in enumerate(COMPARE):
                v = diff[:, j]
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "control": b,
                        "metric": f,
                        "n": n,
                        "higher": int(sum(v > 0)),
                        "lower": int(sum(v < 0)),
                        "same": int(sum(v == 0)),
                        "delta_ppm": round(vals[:, j].mean()),
                        "lo_ppm": round(bounds[0, j]),
                        "hi_ppm": round(bounds[1, j]),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(root, first):
    out = root / "summary"
    part = "first" if first else "all"
    scripts = {
        "draw": "draw_simultaneous",
        "grade": "grade_simultaneous",
        "audit": "audit_simultaneous",
    }
    sources = {k: inputs(root / k, part, s) for k, s in scripts.items()}
    if (
        sources["grade"][0]["draw"] != digest(root / "draw/protocol.json")
        or sources["audit"][0]["draw"] != digest(root / "draw/all/done.json")
        or sources["grade"][0]["baselines"]
        != [sources["audit"][0][k] for k in ("control", "baseline")]
        or not root.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Unpaired archives")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "archives": {k: digest(root / k / "protocol.json") for k in scripts},
            "helpers": signature(tuple(scripts.values())),
        },
    )
    stamp = digest(out / "protocol.json")
    saved = {}
    rows = []
    pilot = None if first else inputs(out, "first", "summarize_simultaneous")[1]
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, files, i) for k, (_, files) in sources.items()}
        hashes = {k: files[name] for k, (_, files) in sources.items()}
        g = data["grade"]
        a = data["audit"]
        if (
            g["input"] != hashes["draw"]
            or a["input"] != g["input"]
            or a["unseen"] != g["unseen"]
            or set(g["scores"]) != {v + "_" + m for v in VERSIONS for m in ARMS}
        ):
            raise ValueError("Mixed rows")
        for k, metrics in g["scores"].items():
            compare(metrics, a["results"][k])
        row = {
            "source": stamp,
            "rank": i,
            "hashes": hashes,
            "unseen": g["unseen"],
            "scores": g["scores"],
        }
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    if not first and sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Unexpected novelty cohort")
    finish(out, part, saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
