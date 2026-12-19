"""Design-level effects of the role source and the generated drawing."""

import numpy as np
from program_peer_tables import FIELDS
from project_geometry_amounts import NAMES
from summarize_visual_mates import interval

MAIN = "contour_tight"
GROUPS = ("both", "geometry_only", "program_only", "neither")
METRICS = (
    "joint",
    "verified",
    "t2",
    "full_rule",
    "own",
    "t1_fail",
    "complete",
    "iou_ppm",
    "f1_ppm",
)
ARMS = ("E", "P", "G")
LINKS = (("E", "G"), ("E", "P"), ("P", "G"))


def stratum(s):
    return GROUPS[2 * (1 - s["G_" + MAIN]["complete"]) + 1 - s["P_" + MAIN]["complete"]]


def gate(a, b):
    if a["n"] != b["n"]:
        raise ValueError("Unequal denominators")
    return (
        a["joint"] > b["joint"]
        and a["verified"] > b["verified"]
        and a["t2"] >= b["t2"]
        and a["t1_fail"] <= b["t1_fail"]
        and all(a[k] >= b[k] - 1000 * a["n"] for k in ("iou_ppm", "f1_ppm"))
    )


def contrasts(scores, mode):
    # Design x contrast x endpoint. Use the same bootstrap draw for all terms.
    values = {
        k: np.array(
            [[s[k + "_" + mode][m] for m in METRICS] for s in scores], dtype=np.int64
        )
        for k in ARMS
    }
    delta = np.stack([values[a] - values[b] for a, b in LINKS], axis=1)
    if not np.array_equal(delta[:, 0], delta[:, 1] + delta[:, 2]):
        raise ValueError("Broken decomposition")
    scale = np.array([1e6 if m.endswith("_ppm") else 1 for m in METRICS])
    stats = interval((delta / scale).reshape(len(scores), -1)).reshape(
        3, len(METRICS), 3
    )
    for j, (a, b) in enumerate(LINKS):
        for h, m in enumerate(METRICS):
            d = delta[:, j, h]
            avg, lo, hi = stats[j, h]
            yield {
                "mode": mode,
                "method": a,
                "control": b,
                "metric": m,
                "higher": int((d > 0).sum()),
                "lower": int((d < 0).sum()),
                "ppm": avg,
                "lo": lo,
                "hi": hi,
            }


def totals(group, seq, keys):
    for k in keys:
        yield {
            "group": group,
            "method": k,
            "n": len(seq),
            **{m: sum(r[k][m] for r in seq) for m in FIELDS},
        }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)) or sum(
        r["unseen"] for r in rows
    ) != 111:
        raise ValueError("Wrong study population")
    keys = ["G_equal", "P_equal"] + [k + "_" + m for m in NAMES for k in ARMS]
    scores = [r["scores"] for r in rows]
    for s in scores:
        if set(s) != set(keys):
            raise ValueError("Missing controls")
        for k, z in s.items():
            ref = s[("G" if k.startswith("G_") else "P") + "_equal"]
            if any(
                z[f] != ref[f] for f in ("complete", "matched", "generation_rejected")
            ):
                raise ValueError("Different initial drawings")
            if (
                z["joint"] != z["verified"] * z["own"] * z["full_rule"]
                or z["verified"] > z["complete"]
            ):
                raise ValueError("Invalid joint or verification")
    summary = list(totals("all", scores, keys))
    summary.extend(totals("unseen", [r["scores"] for r in rows if r["unseen"]], keys))
    for group in GROUPS:
        summary.extend(
            totals(
                group,
                [s for s in scores if stratum(s) == group],
                [k + "_" + MAIN for k in ARMS],
            )
        )
    return {
        "symmetric_scores.csv": summary,
        "symmetric_effects.csv": [e for m in NAMES for e in contrasts(scores, m)],
    }
