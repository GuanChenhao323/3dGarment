"""Compute paired effects of the common margin and the two generator controls."""

from refine_generated_ease import POLICIES

G, P, E, N = POLICIES
MEASURES = (
    "t2",
    "verified",
    "joint",
    "own",
    "t1_fail",
    "bad_design",
    "post_bad",
    "iou_ppm",
    "f1_ppm",
)
CONTRASTS = ((E, P), (E, G), (N, E), (N, P), (N, G), (P, G))


def useful(after, before):
    return int(
        after["joint"] > before["joint"]
        and after["t2"] >= before["t2"]
        and after["verified"] >= before["verified"]
        and after["t1_fail"] <= before["t1_fail"]
        and all(
            after[k] >= before[k] - 1000 * after["n"] for k in ("iou_ppm", "f1_ppm")
        )
    )


def comparison(group, stage_a, a, stage_b, b):
    for k in MEASURES:
        delta = [
            r["results"][a][stage_a][k] - r["results"][b][stage_b][k] for r in group
        ]
        yield {
            "stage": stage_a,
            "method": a,
            "control_stage": stage_b,
            "control": b,
            "measure": k,
            "n": len(delta),
            "difference": sum(delta),
            "higher": sum(x > 0 for x in delta),
            "lower": sum(x < 0 for x in delta),
        }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Changed split")
    scores = []
    changes = []
    gates = []
    by = {}
    for tag, n in (("all", 500), ("new", 4), ("lost", 2)):
        group = [r for r in rows if tag == "all" or tag in r["tags"]]
        if len(group) != n:
            raise ValueError("Missing recipient")
        for m in POLICIES if tag == "all" else (E, N):
            policies = [r["results"][m] for r in group]
            for stage in ("before", "after"):
                q = [v[stage] for v in policies]
                stats = {k: sum(v[k] for v in q) for k in q[0]}
                scores.append(
                    {
                        "support": tag,
                        "stage": stage,
                        "method": m,
                        "n": n,
                        "refined": sum(v["moved"] for v in policies),
                        "ease_requests": sum(v["ease"] for v in policies),
                        **stats,
                    }
                )
                if tag == "all":
                    by[stage, m] = scores[-1]
    for m, counts in zip(
        POLICIES,
        ((109, 76, 63), (104, 73, 58), (108, 76, 64), (105, 72, 62)),
        strict=True,
    ):
        a = by["before", m]
        if tuple(a[k] for k in ("t2", "verified", "joint")) != counts:
            raise ValueError("Baseline drift")
        changes.extend(comparison(rows, "after", m, "before", m))
        gates.append({"method": m, "useful": useful(by["after", m], a)})
    for stage in ("before", "after"):
        for a, b in CONTRASTS:
            changes.extend(comparison(rows, stage, a, stage, b))
    gates.append(
        {
            "method": "reconsider_prior",
            "useful": int(
                gates[-1]["useful"] and useful(by["after", N], by["after", E])
            ),
        }
    )
    return {
        "generated_ease_scores.csv": scores,
        "generated_ease_changes.csv": changes,
        "generated_ease_decision.csv": gates,
    }
