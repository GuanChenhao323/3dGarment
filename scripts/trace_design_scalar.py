"""Trace successes shared across the four intervention times at the design level."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

CROSS = ("original", "before", "after", "both")
FIELDS = ("verified", "self_verified", "self_joint", "free_pass", "strict", "t2")


def trace(rows):
    cells = []
    timing = []
    for tag in sorted(set().union(*(r["tags"] for r in rows))):
        seq = [r["scores"] for r in rows if tag in r["tags"]]
        for k in FIELDS:
            data = np.array([[z[m][k] for m in CROSS] for z in seq])
            if not np.isin(data, [0, 1]).all():
                raise ValueError("Expected binary indicators")
            a, b, c, d = data.T
            counts = Counter(map(tuple, data.tolist()))
            for mask, n in sorted(counts.items()):
                cells.append(
                    dict(
                        support=tag,
                        metric=k,
                        n=n,
                        **dict(zip(CROSS, mask, strict=True)),
                    )
                )
            effects = np.stack([b - a, d - c, c - a, d - b, d - c - b + a], axis=1)
            for name, delta, ci in zip(
                (
                    "closure",
                    "closure_given_solve",
                    "solve",
                    "solve_given_closure",
                    "interaction",
                ),
                effects.T,
                interval(effects),
                strict=True,
            ):
                timing.append(
                    {
                        "support": tag,
                        "metric": k,
                        "stage": name,
                        "n": len(seq),
                        "total": int(delta.sum()),
                        "positive": int((delta > 0).sum()),
                        "negative": int((delta < 0).sum()),
                        "ppm": ci[0],
                        "lo": ci[1],
                        "hi": ci[2],
                    }
                )
    return {"strata.csv": cells, "contrasts.csv": timing}


def validation(rows):
    table = []
    for tag in sorted(set().union(*(r["tags"] for r in rows))):
        seq = [r["scores"] for r in rows if tag in r["tags"]]
        for m in ("both", "after", "before", "address", "shift", "constant", "pooled"):
            c = Counter()
            for r in seq:
                a, b = r["original"], r[m]
                diff = b["verified"] - a["verified"]
                if diff and a["valid"] and b["valid"]:
                    c["win" if diff > 0 else "loss"] += 1
                    sign = "gain" if diff > 0 else "drop"
                    c[sign + "_same"] += 1 - b["map_changed"]
                    c[sign + "_own"] += b["self"] if diff > 0 else a["self"]
                    c[sign + "_joint"] += (
                        b["self_joint"] if diff > 0 else a["self_joint"]
                    )
                    c[sign + "_exact"] += (
                        b["exact_verified"] if diff > 0 else a["exact_verified"]
                    )
                elif diff:
                    c["new_valid" if diff > 0 else "new_failure"] += 1
                delta = b["free_over"] - a["free_over"]
                if a["valid"] and b["valid"]:
                    if a["free_matched"] != b["free_matched"]:
                        raise ValueError("Anchor drift")
                    c["fewer"] += int(delta < 0)
                    c["more"] += int(delta > 0)
                    c["same"] += int(delta == 0)
                    c["net_over"] += delta
                c["method_only"] += int(b["verified"] and not r["address"]["verified"])
                c["address_only"] += int(r["address"]["verified"] and not b["verified"])
            keys = (
                "win",
                "loss",
                "new_valid",
                "new_failure",
                "gain_same",
                "drop_same",
                "gain_own",
                "drop_own",
                "gain_joint",
                "drop_joint",
                "gain_exact",
                "drop_exact",
                "fewer",
                "more",
                "same",
                "net_over",
                "method_only",
                "address_only",
            )
            table.append(
                dict(support=tag, method=m, n=len(seq), **{k: c[k] for k in keys})
            )
    return table


def run(grade, out, first):
    part = "first" if first else "all"
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private output required")
    _, files = inputs(grade, part, "grade_design_scalar")
    rows = [checked(grade, files, i) for i in range(113, 121 if first else 501)]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("grade_design_scalar", "summarize_visual_mates", "draw_port_stream")
            ),
            "grade": digest(grade / "protocol.json"),
        },
    )
    finish(out, part, {}, {**trace(rows), "scores.csv": validation(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("grade", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
