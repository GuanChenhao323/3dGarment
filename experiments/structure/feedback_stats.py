"""Paired outcomes for the two contexts, including every rejection."""

from experiments.structure import corner_stats as prior

MODES = ("coupled", "local", "neighbor")
ARMS = ("autonomous", "supplied")
MEASURES = ("address", "address_cut", "bad_address")
PAIRS = (("local", "coupled"), ("neighbor", "coupled"), ("neighbor", "local"))


def gate(results, a, b, arm):
    t, u = (results[arm, m, "final"] for m in (a, b))
    v, w = (results[arm, m, "raw"] for m in (a, b))
    return {
        "joint": int(
            t["joint"] > u["joint"] if arm == "supplied" else t["joint"] >= u["joint"]
        ),
        "cut": int(t["t1_fail"] <= u["t1_fail"] and t["valid"] >= u["valid"]),
        "preserve": int(
            t["address"] >= u["address"]
            if arm == "supplied"
            else (v["complete"] >= w["complete"] and t["verified"] >= u["verified"])
        ),
        "fidelity": int(
            all(
                t[k + "_sum"] + 2000 * t["n"] >= u[k + "_sum"]
                for k in ("iou_ppm", "f1_ppm")
            )
        ),
    }


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(rows) != 500 or len(seq) != 42:
        raise ValueError("Support")
    out = {}
    paired = []
    decision = []
    for arm in ARMS:
        for stage in ("raw", "final"):
            z = {m: [r["scores"][arm][m][stage] for r in seq] for m in MODES}
            for m, group in z.items():
                if any(
                    sum(s[k] for k in prior.COUNTS[:4]) != 1
                    or s["peak_um"] > (0 if stage == "raw" else 10000)
                    or s["joint"] != s["verified"] * s["self_pass"] * s["full_rule"]
                    for s in group
                ):
                    raise ValueError("Invalid grade")
                counts = {
                    k: sum(s[k] for s in group)
                    for k in (
                        *prior.COUNTS,
                        "directed",
                        "full_rule",
                        "self_pass",
                        "joint",
                    )
                }
                scores = {
                    k: sum(s[k] for s in group) if arm == "supplied" else -1
                    for k in MEASURES
                }
                sums = {
                    k + "_sum": sum(s[k] for s in group)
                    for k in ("iou_ppm", "f1_ppm", "cd_um")
                }
                out[arm, m, stage] = {
                    "arm": arm,
                    "model": m,
                    "stage": stage,
                    "n": len(seq),
                    **counts,
                    **scores,
                    **sums,
                    "peak_um": max(s["peak_um"] for s in group),
                }
            for a, b in PAIRS:
                for metric in (
                    "complete",
                    "t1_fail",
                    "verified",
                    "joint",
                    "address",
                    "address_cut",
                ):
                    if arm == "autonomous" and metric in MEASURES:
                        continue
                    x = [s[metric] - t[metric] for s, t in zip(z[a], z[b], strict=True)]
                    paired.append(
                        {
                            "arm": arm,
                            "stage": stage,
                            "model": a,
                            "control": b,
                            "metric": metric,
                            "higher": x.count(1),
                            "lower": x.count(-1),
                            "same": x.count(0),
                        }
                    )
    for a, b in PAIRS:
        flags = {
            arm + "_" + k: v for arm in ARMS for k, v in gate(out, a, b, arm).items()
        }
        decision.append(
            {"model": a, "control": b, **flags, "pass": int(all(flags.values()))}
        )
    return {
        "feedback_scores.csv": list(out.values()),
        "feedback_changes.csv": paired,
        "feedback_gate.csv": decision,
    }
