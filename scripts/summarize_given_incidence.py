"""Audit a privileged graph diagnostic and standardize outcomes at equal target stitch count."""

import argparse
from collections import defaultdict
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from score_given_incidence import COMMON, COUNTS, PLANS
from summarize_visual_archive import rows
from summarize_visual_mates import write


def overlap(records):
    """Use every design in strata containing both types. Standardize to unseen frequencies."""
    strata = defaultdict(lambda: [[], []])
    for r in records:
        strata[r["n_gt"]][r["unseen"]].append(r)
    shared = [pair for pair in strata.values() if all(pair)]
    if not shared:
        raise ValueError("No overlap")
    n0, n1 = [sum(len(s[k]) for s in shared) for k in (0, 1)]
    seen = [(r, len(b) / len(a)) for a, b in shared for r in a]
    unseen = [(r, 1.0) for a, b in shared for r in b]
    allrows = []
    for group, values, n in (("seen", seen, n0), ("unseen", unseen, n1)):
        if abs(sum(w for _, w in values) - n1) > 1e-7:
            raise ValueError("Wrong weighting")
        summary = {"support": group, "n": n, "strata": len(shared), "standard_n": n1}
        for k in records[0]:
            if k not in ("n_gt", "unseen"):
                summary[k + "_ppm"] = round(1e6 * sum(r[k] * w for r, w in values) / n1)
        allrows.append(summary)
    return allrows


def reconcile(r, raw, trace):
    if not r["valid"] or r["solver_failed"]:
        raise ValueError("Investigate missing outcome before summarizing")
    bad = set(trace[r["method"] + "_result"]["bad"])
    alt = set(trace[r["method"] + "_result"]["alt_bad"])
    original = set(trace["direct"])
    locked = set(trace["locked"])
    if (
        not locked <= bad
        or not set(trace["alt_locked"]) <= alt
        or len(locked) != r["blocked"]
        or r["over"] != len(bad)
        or r["fixed"] != len(original - bad)
        or r["harmed"] != len(bad - original)
        or r["blocked"] != r["blocked_after"]
        or r["over"] != raw["over"] - r["fixed"] + r["harmed"]
    ):
        raise ValueError("Inconsistent failure sets")
    if any(
        r[k] != raw[k] for k in (*COMMON, "blocked", "ceiling", "iou", "f1", "unseen")
    ):
        raise ValueError("Different assignment")
    if (
        r["blocked"] != r["blocked_equal"] + r["blocked_ease"] + r["blocked_gather"]
        or r["ref_blocked"] != len(locked & set(trace["ref_bad"]))
        or r["blocked_on_clean"] + r["ref_blocked"] != len(locked)
    ):
        raise ValueError("Wrong blocker categories")
    if (
        r["pass_all"] != int(not bad)
        or r["passed_transfer"] != int(r["complete"] and not alt)
        or r["pass_all"] > r["ceiling"]
        or r["passed_transfer"] > r["transfer_ceiling"]
        or r["complete"] != int(r["matched"] == r["n_gt"])
        or not 0 <= r["same_label"] <= r["matched"] <= r["n_gt"]
    ):
        raise ValueError("Invalid verdict")


def run(scores, structure, generated, out):
    cfg = read(scores / "protocol.json")
    if (
        cfg["audit"] != digest(structure / "rows.csv")
        or cfg["paired"] != read(generated / "protocol.json")["paired"]
    ):
        raise ValueError("Unrelated cohorts")
    graphs = [r for r in rows(structure / "rows.csv") if r["method"] == "joint"]
    old = [r for r in rows(generated / "scores.csv") if r["method"] == "visual_program"]
    calls = rows(scores / "cases.csv")
    if [(int(r["rank"]), r["method"]) for r in calls] != [
        (i, m) for i in range(1, 501) for m in PLANS
    ] or calls[: 8 * len(PLANS)] != rows(scores / "pilot.csv"):
        raise ValueError("Missing design or changed pilot")
    table = []
    features = []
    for i, (a, b) in enumerate(zip(graphs, old, strict=True), 1):
        case = read(scores / f"case_{i:03d}.json")
        meta = case["meta"]
        if (
            i != meta["rank"]
            or any(int(r["rank"]) != i for r in (a, b))
            or int(a["unseen"]) != meta["unseen"]
            or not int(a["target"]) == int(b["n_gt"]) == meta["n_gt"]
        ):
            raise ValueError("Wrong design")
        data = {m: {**meta, "method": m, **case["stats"][m]} for m in PLANS}
        for j, (m, r) in enumerate(data.items()):
            if {k: str(v) for k, v in r.items()} != calls[(i - 1) * len(PLANS) + j]:
                raise ValueError("Invalid saved case")
            reconcile(r, data["raw"], case["trace"])
            table.append(r)
        v = data["visual_program"]
        features.append(
            {
                "unseen": v["unseen"],
                "n_gt": v["n_gt"],
                "ref_pass": v["ref_pass"],
                "image_exact": int(a["exact"]),
                "image_complete": int(b["complete"]),
                "image_directed": int(b["directed"]),
                "image_ceiling": int(b["ceiling"]),
                "given_complete": v["complete"],
                "given_ceiling": v["ceiling"],
                "given_transfer_ceiling": v["transfer_ceiling"],
                "given_directed": v["pass_all"],
                "given_transfer": v["passed_transfer"],
                "given_declared": data["declared"]["pass_all"],
                "given_iou": v["iou"],
                "given_f1": v["f1"],
            }
        )
    if len(features) != 500 or sum(v["unseen"] for v in features) != 111:
        raise ValueError("Wrong design count")
    totals = []
    for support in ("total", "seen", "unseen"):
        for m in PLANS:
            group = [
                r
                for r in table
                if r["method"] == m
                and (support == "total" or r["unseen"] == int(support == "unseen"))
            ]
            totals.append(
                {
                    "support": support,
                    "method": m,
                    "n": len(group),
                    **{k: sum(r[k] for r in group) for k in (*COMMON, *COUNTS)},
                    **{
                        k + "_ppm": round(1e6 * sum(r[k] for r in group) / len(group))
                        for k in ("iou", "f1")
                    },
                    "lost_transfer": sum(
                        r["pass_all"] > r["passed_transfer"] for r in group
                    ),
                    "gained_transfer": sum(
                        r["pass_all"] < r["passed_transfer"] for r in group
                    ),
                }
            )
    out.mkdir(parents=True, exist_ok=False)
    write(out / "summary.csv", totals)
    write(out / "overlap.csv", overlap(features))
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scores": digest(scores / "cases.csv"),
            "generated": digest(generated / "scores.csv"),
            "audit": cfg["audit"],
        },
    )
    print("reconciled", len(calls))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "structure", "generated", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
