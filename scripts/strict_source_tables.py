"""Paired development contrasts on every input including decoding failures."""

from draw_strict_sources import SELECTORS, SOURCES

KEYS = (
    "rejected",
    "swaps",
    "past_ten",
    "motion_um",
    "clean",
    "cut",
    "t2",
    "joint",
    "common_joint",
    "source_joint",
    "iou_ppm",
    "f1_ppm",
    "matched",
    "hit",
)


def compare(rows, ak, am, bk, bm):
    out = []
    for f in (
        "clean",
        "t2",
        "cut",
        "joint",
        "common_joint",
        "source_joint",
        "iou_ppm",
        "f1_ppm",
    ):
        d = [r["scores"][ak][am][f] - r["scores"][bk][bm][f] for r in rows]
        out.append(
            {
                "selector": ak,
                "source": am,
                "control_selector": bk,
                "control": bm,
                "metric": f,
                "difference": sum(d),
                "higher": sum(x > 0 for x in d),
                "lower": sum(x < 0 for x in d),
            }
        )
    return out


def decision(g, k):
    a = g["emitted"]
    cost = int(
        a["cut"] <= 11
        and a["iou_ppm"] >= 336960347 - 2500000
        and a["f1_ppm"] >= 308648847 - 2500000
    )
    ahead = int(a["clean"] > max(g["equal"]["clean"], g["procedure"]["clean"]))
    return {
        "selector": k,
        "fidelity_cut": cost,
        "beats_simple": ahead,
        "beats_shift": int(a["clean"] > g["shift"]["clean"]),
        "screen": cost * ahead,
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Changed cohort")
    summary = []
    pairs = []
    gate = []
    for k in SELECTORS:
        g = {}
        for m in SOURCES:
            seq = [r["scores"][k][m] for r in rows]
            for x in seq:
                if (
                    set(x) != set(KEYS)
                    or not 0 <= x["joint"] <= x["clean"] <= x["t2"] <= 1
                    or x["joint"]
                    != x["common_joint" if k == "common" else "source_joint"]
                    or x["past_ten"] > x["swaps"]
                    or (x["rejected"] and sum(x.values()) != 1)
                ):
                    raise ValueError("Inconsistent design")
            a = {f: sum(x[f] for x in seq) for f in KEYS}
            if a["rejected"] != 32 or a["cut"] > 11:
                raise ValueError("Changed failures")
            g[m] = a
            summary.append({"selector": k, "source": m, "n": len(rows), **a})
            if m != "emitted":
                pairs.extend(compare(rows, k, "emitted", k, m))
            if k == "own":
                pairs.extend(compare(rows, k, m, "common", m))
        if [
            g["emitted"][f]
            for f in (
                "swaps",
                "past_ten",
                "clean",
                "cut",
                "t2",
                "joint",
                "iou_ppm",
                "f1_ppm",
            )
        ] != [153, 84, 82, 10, 130, 68, 335608699, 307426617]:
            raise ValueError("Changed Direct")
        gate.append(decision(g, k))
    return {
        "strict_source_scores.csv": summary,
        "strict_source_pairs.csv": pairs,
        "strict_source_gate.csv": gate,
    }
