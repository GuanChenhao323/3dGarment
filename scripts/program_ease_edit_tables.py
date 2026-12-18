"""Count the extra edit permissions on fixed 8B parent drawings."""

import numpy as np
from cluster_plan_rules import cluster
from screen_panel_edits import counts
from summarize_visual_mates import interval

PARENTS = {"equal": 59, "emitted": 76, "procedure": 73}
STORED = ("emitted", "procedure", "prior")
METHODS = (
    *STORED,
    *(m + "_plain" for m in STORED),
    "flipped",
    "equal",
    "proportional",
    "reject",
    "cuttable",
)
PAIRS = (
    *((m, m + "_plain") for m in STORED),
    *(
        ("emitted", m)
        for m in ("flipped", "procedure", "prior", "equal", "proportional")
    ),
)
METRICS = ("false", "miss", "error")


def extra(edits, k):
    plain = k + "_plain"
    allowed = wrong = 0
    for x in edits:
        a = x["approvals"]
        if a[k] < a[plain]:
            raise ValueError("Ease removed an equality approval")
        if a[k] > a[plain]:
            if x["allowed"]:
                allowed += 1
            else:
                wrong += 1
    return allowed, wrong


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Changed population")
    scores = []
    pairs = []
    more = []
    tests = []
    for p, num in PARENTS.items():
        active = [r for r in rows if p in r["parents"]]
        if len(active) != num:
            raise ValueError("Different eligible count")
        labels = [r["graph"] for r in active]
        seq = [r["parents"][p] for r in active]
        n = np.array([len(g) for g in seq])
        if n.min() < 4 or np.any(n % 4):
            raise ValueError("Missing edits")
        legal = sum(e["allowed"] for g in seq for e in g)
        cut = sum(e["cut"] for g in seq for e in g)
        zeros = np.array([sum(e["zero"] for e in g) for g in seq])
        if np.any(zeros >= n):
            raise ValueError("No executable edit")
        rates = {}
        for m in METHODS:
            c = np.array([counts(g, m) for g in seq])
            rates[m] = c / n[:, None]
            scores.append(
                {
                    "parent": p,
                    "method": m,
                    "n": 500,
                    "available": num,
                    "missing": 500 - num,
                    "edits": int(n.sum()),
                    "zero": int(zeros.sum()),
                    "executable_error_ppm": round(1e6 * np.mean(c[:, 2] / (n - zeros))),
                    "allowed": legal,
                    "cut": cut,
                    "correct_approvals": legal - int(c[:, 1].sum()),
                    **dict(zip(METRICS, c.sum(axis=0).tolist(), strict=True)),
                    **{
                        k + "_ppm": round(1e6 * t)
                        for k, t in zip(METRICS, rates[m].mean(axis=0), strict=True)
                    },
                }
            )
        for m in STORED:
            good, bad = zip(*(extra(g, m) for g in seq), strict=True)
            more.append(
                {
                    "parent": p,
                    "method": m,
                    "available": num,
                    "extra_allowed": sum(good),
                    "extra_false": sum(bad),
                    "parents_allowed": sum(v > 0 for v in good),
                    "parents_false": sum(v > 0 for v in bad),
                }
            )
        for a, b in PAIRS:
            delta = rates[a] - rates[b]
            ci = interval(delta)
            groups = cluster(labels, delta)
            for j, k in enumerate(METRICS):
                pairs.append(
                    {
                        "parent": p,
                        "method": a,
                        "control": b,
                        "metric": k,
                        "available": num,
                        "better": int(sum(delta[:, j] < 0)),
                        "worse": int(sum(delta[:, j] > 0)),
                        "delta_ppm": int(ci[j, 0]),
                        "lo_ppm": int(ci[j, 1]),
                        "hi_ppm": int(ci[j, 2]),
                        "groups": groups[j]["groups"],
                        "group_lo_ppm": groups[j]["lo_ppm"],
                        "group_hi_ppm": groups[j]["hi_ppm"],
                    }
                )
            tests.append(
                {
                    "parent": p,
                    "method": a,
                    "control": b,
                    "advance": int(
                        ci[2, 2] < 0
                        and groups[2]["hi_ppm"] < 0
                        and delta[:, 0].mean() <= 0
                    ),
                }
            )
    return {
        "program_ease_edit_scores.csv": scores,
        "program_ease_edit_pairs.csv": pairs,
        "program_ease_edit_extras.csv": more,
        "program_ease_edit_gate.csv": tests,
    }
