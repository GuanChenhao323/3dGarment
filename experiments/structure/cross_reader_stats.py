"""Paired contrasts for a layout-by-reader factorial with attachment controls."""

import numpy as np
from cluster_plan_rules import cluster

LAYOUTS = ("height", "marginal")
POLICIES = ("raw", "equal", "mode", "attach_image", "attach_shift", "image", "shift")
SUPPORT = {"all": 500, "unseen": 111, "novel": 42}
METRICS = ("joint", "verified", "full_rule", "t2", "t1_fail", "iou_ppm", "f1_ppm")
COUNTS = (
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "valid",
    "complete",
    "matched",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "t2",
    "strict",
    "verified",
    "lost",
    "reassigned",
)
EXTRA = (
    "full_rule",
    "self_pass",
    "joint",
    "hits",
    "gather_hits",
    "plain_hits",
    "ease_hits",
)


def contrasts():
    out = {}
    for arm in LAYOUTS:
        for a, b in (
            ("image", "mode"),
            ("image", "shift"),
            ("image", "equal"),
            ("image", "attach_image"),
            ("attach_image", "mode"),
            ("shift", "mode"),
            ("shift", "attach_shift"),
        ):
            out[f"{arm}_{a}_vs_{b}"] = [(arm, a, 1), (arm, b, -1)]
    for k in ("mode", "image", "shift"):
        out["layout_" + k] = [("height", k, 1), ("marginal", k, -1)]
    out["interaction"] = [
        ("height", "image", 1),
        ("height", "mode", -1),
        ("marginal", "image", -1),
        ("marginal", "mode", 1),
    ]
    out["total"] = [("height", "image", 1), ("marginal", "mode", -1)]
    return out


def summarize(group, arm, policy, seq):
    z = [r["scores"][arm][policy] for r in seq]
    n = len(z)
    t = {
        "group": group,
        "layout": arm,
        "policy": policy,
        "n": n,
        "has_commands": int(policy != "raw"),
    }
    t.update({k: sum(v[k] for v in z) for k in COUNTS})
    t.update({k: sum(v[k] for v in z) if policy != "raw" else 0 for k in EXTRA})
    if sum(t[k] for k in COUNTS[:4]) != n or any(
        s["peak_um"] > 10000
        or s["joint"] > min(s["full_rule"], s["verified"], s["self_pass"])
        for s in z
    ):
        raise ValueError("Budget or outcome")
    t["peak_um"] = max(s["peak_um"] for s in z)
    for k in ("iou_ppm", "f1_ppm", "cd_um"):
        t[k + "_sum"] = sum(v[k] for v in z)
        t[k] = round(t[k + "_sum"] / n)
    return t


def changes(seq):
    vectors = {
        key: np.array(
            [
                [
                    sum(w * r["scores"][arm][mode][k] for arm, mode, w in terms)
                    for k in METRICS
                ]
                for r in seq
            ],
            dtype=np.int64,
        )
        for key, terms in contrasts().items()
    }
    a = vectors["height_image_vs_mode"]
    b = vectors["marginal_image_vs_mode"]
    if not (
        np.array_equal(a - b, vectors["interaction"])
        and np.array_equal(a + vectors["layout_mode"], vectors["total"])
        and np.array_equal(b + vectors["layout_image"], vectors["total"])
    ):
        raise ValueError("Layout attribution")
    for arm in LAYOUTS:
        if not np.array_equal(
            vectors[arm + "_image_vs_mode"],
            vectors[arm + "_image_vs_attach_image"]
            + vectors[arm + "_attach_image_vs_mode"],
        ):
            raise ValueError("Execution attribution")
    return vectors


def paired(group, seq):
    out = []
    vectors = changes(seq)
    keys = list(vectors)
    matrix = np.concatenate(list(vectors.values()), axis=1)
    # Express binary differences in ppm and fidelity differences in ppm of IoU or F1.
    scale = np.array([1e6 if k.endswith("_ppm") else 1 for k in METRICS] * len(keys))
    labels = [r["group"] for r in seq]
    intervals = cluster(labels, (matrix / scale).tolist())
    for j, z in enumerate(intervals):
        name = keys[j // len(METRICS)]
        k = METRICS[j % len(METRICS)]
        d = matrix[:, j]
        out.append(
            {
                "group": group,
                "contrast": name,
                "metric": k,
                "n": len(seq),
                "positive": int(sum(d > 0)),
                "negative": int(sum(d < 0)),
                "sum": int(sum(d)),
                "clusters": z["groups"],
                "delta": z["delta_ppm"],
                "lo": z["lo_ppm"],
                "hi": z["hi_ppm"],
            }
        )
    return out


def tables(rows):
    scores = []
    comparisons = []
    decision = []
    for group, n in SUPPORT.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Changed population")
        results = {
            (a, k): summarize(group, a, k, seq) for a in LAYOUTS for k in POLICIES
        }
        scores.extend(results.values())
        effects = paired(group, seq)
        comparisons.extend(effects)
        if group != "all":
            continue
        for arm in LAYOUTS:
            a, b, c = [results[arm, k] for k in ("image", "mode", "shift")]
            [ci] = [
                z
                for z in effects
                if z["contrast"] == arm + "_image_vs_mode" and z["metric"] == "joint"
            ]
            flags = {
                "joint": int(ci["lo"] > 0),
                "shift": int(a["joint"] > c["joint"]),
                "verify": int(a["verified"] >= b["verified"]),
                "cut": int(a["t1_fail"] <= b["t1_fail"]),
                "fidelity": int(
                    all(a[k] >= b[k] - 2000 * n for k in ("iou_ppm_sum", "f1_ppm_sum"))
                ),
            }
            decision.append({"layout": arm, **flags, "pass": int(all(flags.values()))})
    for t in decision:
        t["transfer"] = int(all(r["pass"] for r in decision))
    return {
        "cross_reader_scores.csv": scores,
        "cross_reader_pairs.csv": comparisons,
        "cross_reader_gate.csv": decision,
    }
