"""Audit the blind cut decisions and reuse the selected score without changing commands."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read

from experiments.structure import corner_stats as stats
from experiments.structure import corner_transitions as previous
from experiments.structure import select_corner_cut as src

STUDY = "corner_select_grade"
store = src.store
C = src.CANDIDATES
FREE = ("free_image", "free_mode", "free_equal")
MAIN = "coupled_image"
PAIRS = (
    [(MAIN, b) for b in (*FREE, *C) if b != MAIN]
    + [(a, "base_" + a) for a in C]
    + [(a, "free_" + a.split("_")[-1]) for a in C if a != MAIN]
)


def evaluate(i, items, sig):
    selection, original = items
    if original["input"][src.draw.STUDY] != selection["input"][src.draw.STUDY]:
        raise ValueError("Different generation")
    scores = {}
    shift = {}
    switches = {}
    for a in (*C, *FREE):
        z = original["scores"][a]
        owner = selection["selected"].get(a, a)
        expected = (
            "free_" + src.draw.ARMS[a][2]
            if a in C and z["raw"]["valid"] and z["raw"]["t1_fail"]
            else a
        )
        if owner != expected or src.draw.ARMS[a][2] != src.draw.ARMS[owner][2]:
            raise ValueError("Illegal choice")
        scores[a] = original["scores"][owner]
        shift[a] = original["shift"][owner]
        if a in C:
            scores["base_" + a] = z
            shift["base_" + a] = original["shift"][a]
            switches[a] = int(owner != a)
    return {
        **{k: original[k] for k in ("group", "unseen", "novel", "exact")},
        "scores": scores,
        "shift": shift,
        "switches": switches,
    }


def intervals(group, rows):
    cl = defaultdict(list)
    for i, r in enumerate(rows):
        cl[json.dumps(r["group"])].append(i)
    n = len(cl)
    w = np.random.default_rng(272).multinomial(n, np.full(n, 1 / n), size=10000)
    denom = (w @ np.array([len(q) for q in cl.values()]))[:, None]
    data = {
        k: np.array(
            [[r["scores"][k]["final"][j] for j in stats.METRICS] for r in rows],
            dtype=np.int64,
        )
        for k in rows[0]["scores"]
    }
    for a, b in PAIRS:
        d = data[a] - data[b]
        d[:, : len(stats.BINARY)] *= 1000000
        matrix = np.stack([d[idx].sum(0) for idx in cl.values()])
        lo, hi = np.quantile((w @ matrix) / denom, [0.025, 0.975], axis=0)
        for j, k in enumerate(stats.METRICS):
            yield {
                "group": group,
                "arm": a,
                "control": b,
                "metric": k,
                "n": len(rows),
                "clusters": n,
                "positive": int(sum(d[:, j] > 0)),
                "negative": int(sum(d[:, j] < 0)),
                "delta": round(d[:, j].mean()),
                "lo": round(lo[j]),
                "hi": round(hi[j]),
            }


def tables(rows):
    outcomes = []
    effect = []
    decision = []
    shifts = []
    for group, n in stats.SUPPORT.items():
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Split")
        scores = {a: stats.summary(group, sub, a, "final") for a in (*FREE, *C)}
        effect.extend(intervals(group, sub))
        for arm, v in scores.items():
            outcomes.append(
                {**v, "fallback": sum(r["switches"].get(arm, 0) for r in sub)}
            )
        for a in C:
            k = "base_" + a
            u = np.array([r["shift"][k] for r in sub])
            cuts = np.array([r["scores"][k]["final"]["t1_fail"] for r in sub])
            shifts.append(
                {
                    "group": group,
                    "arm": a,
                    "n": n,
                    "p50_um": round(np.median(u)),
                    "p90_um": round(np.percentile(u, 90)),
                    "max_um": int(u.max()),
                    "above100": int(sum(u > 100000)),
                    "cut_above100": int(cuts[u > 100000].sum()),
                }
            )
        if group == "all":
            for b in ("free_image", "coupled_mode", "signal_image", "late_image"):
                [ci] = [
                    v
                    for v in effect
                    if v["arm"] == MAIN and v["control"] == b and v["metric"] == "joint"
                ]
                f = stats.gate(scores[MAIN], scores[b], ci)
                decision.append({"control": b, **f, "pass": int(all(f.values()))})
    for d in decision:
        d["advance"] = int(all(r["pass"] for r in decision[:2]))
    return {
        "corner_cut_scores.csv": outcomes,
        "corner_cut_pairs.csv": effect,
        "corner_cut_gate.csv": decision,
        "corner_shift_tail.csv": shifts,
    }


def run(root, receipt, full, published):
    parent = read(root / src.STUDY / "protocol.json")
    if parent["code"] != digest(Path(src.__file__)) or parent["spec"] != digest(
        src.SPEC
    ):
        raise ValueError("Selection drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": parent["spec"],
        "archives": {src.STUDY: receipt, previous.grade.STUDY: previous.RECEIPT},
        "stats": digest(Path(stats.__file__)),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
