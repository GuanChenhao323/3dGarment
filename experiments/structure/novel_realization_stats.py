"""Keep intended addresses distinct from independently assigned seams."""

from collections import Counter

from experiments.structure import corner_stats as old

ARMS = (
    "free_reader",
    "free_declared",
    "late_declared",
    "coupled_equal",
    "coupled_reader",
    "coupled_declared",
)
FIXED = ("address", "address_cut", "address_miss", "bad_address")
FAIL = ("invalid", "incomplete", "program", "cut", "length", "remaining", "passed")


def cause(z):
    if (
        z["peak_um"] > 10000
        or sum(z[k] for k in old.COUNTS[:4]) != 1
        or z["joint"] != z["verified"] * z["full_rule"] * z["self_pass"]
    ):
        raise ValueError("Invalid score")
    for label, flag in zip(
        FAIL,
        (
            not z["valid"],
            not z["complete"],
            not z["full_rule"],
            z["t1_fail"],
            not z["directed"],
            not z["joint"],
            True,
        ),
        strict=True,
    ):
        if flag:
            return label


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(rows) != 500 or len(seq) != 42 or len({r["rank"] for r in rows}) != 500:
        raise ValueError("Support")
    totals = []
    paired = []
    for arm in (*ARMS, "autonomous"):
        for stage in ("raw", "final"):
            zs = [r["scores"][arm][stage] for r in seq]
            causes = Counter(map(cause, zs))
            if causes["passed"] != sum(z["joint"] for z in zs):
                raise ValueError("Success accounting")
            result = {
                "arm": arm,
                "stage": stage,
                "n": len(seq),
                "seams": sum(r["seams"] for r in seq),
                "target_ok": sum(not r["target_bad"] for r in seq),
                "target_bad": sum(len(r["target_bad"]) for r in seq),
            }
            result.update(
                {
                    k: sum(z[k] for z in zs)
                    for k in (
                        *old.COUNTS,
                        "directed",
                        "full_rule",
                        "self_pass",
                        "joint",
                        "post_complete",
                        "cut_directed",
                        "stable_cut",
                    )
                }
            )
            result.update(
                {k: sum(z[k] for z in zs) if arm != "autonomous" else -1 for k in FIXED}
            )
            result.update({"first_" + k: causes[k] for k in FAIL})
            result.update(
                {
                    k: round(sum(z[k] for z in zs) / len(zs))
                    for k in ("iou_ppm", "f1_ppm", "cd_um")
                }
            )
            result["peak_um"] = max(z["peak_um"] for z in zs)
            totals.append(result)
            if arm == "coupled_declared":
                continue
            for metric in ("complete", "joint", "verified", "t1_fail", "address_cut"):
                if arm == "autonomous" and metric == "address_cut":
                    continue
                diffs = [
                    r["scores"]["coupled_declared"][stage][metric] - z[metric]
                    for r, z in zip(seq, zs, strict=True)
                ]
                paired.append(
                    {
                        "control": arm,
                        "stage": stage,
                        "metric": metric,
                        "higher": diffs.count(1),
                        "lower": diffs.count(-1),
                        "same": diffs.count(0),
                    }
                )
    return {"novel_realization.csv": totals, "novel_realization_pairs.csv": paired}
