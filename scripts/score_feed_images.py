"""Score sealed image contrasts on independently matched, fixed generated addresses."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from intervene_signed_ratios import select
from predict_stitch_program import digest, record_json
from probe_feed_images import MODES
from seam_fragments import signature
from summarize_visual_mates import interval
from train_signed_feed import HIGH, LOW, K


def measure(a, r, d):
    l = np.asarray(a)
    p = np.exp(l)
    if (
        l.shape != (K,)
        or not np.isfinite(l).all()
        or abs(p.sum() - 1) > 1e-8
        or not d > 0
    ):
        raise ValueError("Wrong distribution or donor")
    j = int((p.cumsum() < 0.5).sum())
    x = (1 - 1 / r - LOW) / (HIGH - LOW) * (K - 1)
    if not -1e-6 <= x <= K - 1 + 1e-6:
        raise ValueError("Outside support")
    err = float(d * abs((1 - LOW - j * (HIGH - LOW) / (K - 1)) - 1 / r))
    return {
        "bin": j,
        "hit": int(err <= 3),
        "error": err,
        "nll": float(-np.interp(x, np.arange(K), l)),
    }


def match(u, b, anchor, original, stats):
    ops = anchor["ops"] if anchor else []
    choices = b["pred"]["separate"]
    entry = b["entries"][b["owners"]["separate"]]
    stitches = (
        entry["drawing"].get("geometry", {}).get("stitches", [])
        if stats["valid"]
        else []
    )
    idx = {pair(*s[:2]): j for j, s in enumerate(stitches)}
    if len(idx) != len(choices[0]) or (
        idx and any(len(u[m]) != len(idx) for m in MODES)
    ):
        raise ValueError("Stitch numbering")
    hits = []
    for op in ops:
        if op[0] != "gather":
            continue
        j = idx[pair(*op[1:3])]
        donor = stitches[j][:2].index(op[1])
        rule = choices[0][j]
        correct = bool(rule) and rule[1] == donor
        d = original["before"][j][donor]
        val = {m: measure(u[m][j][donor], op[3], d) for m in MODES}
        if val["image"]["bin"] != choices[2][j][donor]:
            raise ValueError("Median changed")
        hits.append(
            {
                "position": j,
                "correct": correct,
                "other": abs(op[3] - 1.1) > 1e-6,
                "measure": val,
            }
        )
    if (
        sum(o["correct"] for o in hits) != stats["donor"]
        or len(hits) != stats["tp"] + stats["fn"]
        or sum(o["other"] for o in hits) != stats["nonmodal"]
        or sum(o["other"] and o["correct"] for o in hits) != stats["nonmodal_donor"]
    ):
        raise ValueError("Changed addresses")
    return hits


def report(rows):
    tables = []
    paired = []
    for label, tag, n, keep, use in (
        ("all", "total", 500, lambda r: True, lambda h: True),
        ("nonmodal", "other", 303, lambda r: r["other"], lambda h: h["other"]),
        (
            "directed",
            "other",
            303,
            lambda r: r["other"],
            lambda h: h["other"] and h["correct"],
        ),
        (
            "unseen",
            "unseen_other",
            93,
            lambda r: r["other"] and r["unseen"],
            lambda h: h["other"] and h["correct"],
        ),
        ("failed", "other", 303, lambda r: r["failed"], lambda h: True),
    ):
        g = [[h for h in r["hits"] if use(h)] for r in rows if keep(r)]
        if len(g) != (43 if label == "failed" else n):
            raise ValueError("Changed cohort")
        seq = [s for s in g if s]
        pool = [h for s in seq for h in s]
        if not pool:
            raise ValueError("No gathers")
        metrics = {}
        for m in MODES:
            a = [h["measure"][m] for h in pool]
            v = np.array(
                [
                    [
                        np.mean([h["measure"][m][k] for h in s])
                        for k in ("hit", "error", "nll")
                    ]
                    for s in seq
                ]
            )
            metrics[m] = v
            tables.append(
                {
                    "support": tag,
                    "policy": label,
                    "method": m,
                    "n": n,
                    "eligible": len(g),
                    "designs": len(seq),
                    "gathers": len(a),
                    "hits": sum(x["hit"] for x in a),
                    "all_hit": sum(x == 1 for x in v[:, 0]),
                    "mae_um": round(1000 * np.mean([x["error"] for x in a])),
                    "nll_micro": round(1e6 * np.mean([x["nll"] for x in a])),
                    "changed": sum(
                        h["measure"][m]["bin"] != h["measure"]["image"]["bin"]
                        for h in pool
                    ),
                }
            )
        for m, c in (
            ("image", "mixture"),
            ("contrast", "sharp"),
            ("contrast", "image"),
        ):
            delta = metrics[m] - metrics[c]
            for metric, x, (avg, lo, hi) in zip(
                ("hit", "error_mm", "nll"), delta.T, interval(delta), strict=True
            ):
                paired.append(
                    {
                        "support": tag,
                        "policy": label,
                        "method": m,
                        "control": c,
                        "metric": metric,
                        "n": n,
                        "designs": len(seq),
                        "higher": sum(x > 0),
                        "lower": sum(x < 0),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return {"summary.csv": tables, "pairs.csv": paired}


def run(pred, draw, grade, base, vec, out):
    args = [
        (pred, "probe_feed_images"),
        (draw, "draw_signed_feed"),
        (grade, "grade_signed_feed"),
        (base, "grade_panel_vectors"),
        (vec, "draw_panel_vectors"),
    ]
    meta, h = zip(*(inputs(d, "all", s) for d, s in args), strict=True)
    _, small = inputs(pred, "first", "probe_feed_images")
    if (
        meta[0]["draw"] != digest(draw / "all/done.json")
        or meta[1]["base"] != digest(vec / "all/done.json")
        or meta[2]["inputs"][0] != digest(draw / "protocol.json")
        or meta[2]["inputs"][2] != digest(base / "protocol.json")
        or any(
            small[f"case_{i:03d}.json"] != h[0][f"case_{i:03d}.json"]
            for i in range(1, 9)
        )
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **signature(
                    tuple(k for _, k in args)
                    + (
                        "intervene_signed_ratios",
                        "train_signed_feed",
                        "summarize_visual_mates",
                    )
                ),
            },
            "sources": [digest(d / "all/done.json") for d, _ in args],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(1, 501):
        f = f"case_{i:03d}.json"
        p, d, g, b, v = [
            checked(root, ff, i) for (root, _), ff in zip(args, h, strict=True)
        ]
        if (
            p["input"] != h[1][f]
            or g["input"][0] != h[1][f]
            or g["input"][2] != h[3][f]
            or d["base"] != h[4][f]
            or b["input"] != h[4][f]
        ):
            raise ValueError("Changed source")
        z = g["scores"]["plain"]["separate"]
        other = g["population"] == "other"
        failed = other and select(g["scores"]) and z["tp"] != z["useful"]
        hits = match(
            p["probabilities"],
            d["paths"]["plain"],
            b["proof"]["late"]["initial"],
            v["drafts"]["late"],
            z,
        )
        row = {
            "rank": i,
            "source": stamp,
            "input": [j[f] for j in h],
            "other": other,
            "unseen": g["unseen"],
            "failed": failed,
            "hits": hits,
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
    finish(out, "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "draw", "grade", "base", "vec", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
