"""Check local count preference and complete image plans against withheld references."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import cover_count_marginals as pred
from experiments.structure import grade_repeated_presence as previous
from experiments.structure.explain_forced_panel_groups import named

STUDY = "cover_count_grade"
GRADE = "4786470efee23d2f849581aa5167d5ceaebc7859173516611907e21f3985a49c"
base = previous.base
ARMS = ("height", *pred.ARMS)
METRICS = (
    "valid",
    "stitches",
    "incidence",
    "oriented",
    "exact",
    "named",
    "exact_named",
)
PARTS = ("retained", "extra", "missing")


def errors(required, active, ref, old, new, lookup, p):
    result = {k: Counter() for k in PARTS}
    for key in set(ref) | set(old) | set(new):
        u, x, y = ref[key], old[key], new[key]
        part = (
            "missing"
            if not set(key) <= active
            else "extra"
            if not set(key) <= required
            else "retained"
        )
        z = result[part]
        z["old"] += int(u != x)
        z["wrong"] += int(u != y)
        z["fixed"] += int(u != x and u == y)
        z["broken"] += int(u == x and u != y)
        z["changed"] += int(x != y)
        z["under"] += max(0, u - y)
        z["over"] += max(0, y - u)
        if u == x or part == "missing" or p is None:
            continue
        hit = (key, u) in lookup
        z["supported"] += int(hit)
        if not hit:
            continue
        delta = p[lookup[key, u]] - p[lookup[key, x]]
        z["prefers_truth"] += int(delta > 1e-10)
        z["prefers_old"] += int(delta < -1e-10)
        z["prefers_fixed"] += int(delta > 1e-10 and u == y)
        z["tie"] += int(abs(delta) <= 1e-10)
    return result


def assess(items, sig, ref, lookup):
    d, h, prior = items
    raw = pred.pred.base.STUDY
    if d["input"][raw] != sig[raw] or prior["input"][raw] != sig[raw]:
        raise ValueError("Unpaired plans")
    old = h["plans"]["height"]
    target = base.old.structure(json.loads(ref["geometry_text"]))
    expected = base.expected(*base.reference(ref))
    counts = Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in target[1])
    required = set(target[0])
    active = set(old["slots"])
    before = named(old)
    scores = {}
    parts = {}
    for k, v in {"height": old, **d["plans"]}.items():
        r = base.grade(v, target, expected)
        if k == "height" and any(
            prior["scores"]["height"][j] != v0 for j, v0 in r.items()
        ):
            raise ValueError("Baseline drift")
        s = {
            **{m: r[m] for m in METRICS[:-1]},
            "exact_named": r["exact"] * r["named"],
            "changed": 0,
            "named_graph": 0,
        }
        if r["valid"]:
            if set(v["slots"]) != active:
                raise ValueError("Roster")
            after = named(v)
            s.update(
                changed=int(v["picks"] != old["picks"]),
                named_graph=int(after == counts),
            )
            if not d["rejected"]:
                p = d["marginals"].get(k)
                parts[k] = errors(required, active, counts, before, after, lookup, p)
        elif not d["rejected"] or k == "height":
            raise ValueError("Invalid plan")
        scores[k] = s
    if bool(d["rejected"]) != bool(not parts):
        raise ValueError("Rejection mismatch")
    return {
        **{k: prior[k] for k in ("group", "unseen", "novel", "missing")},
        "scores": scores,
        "parts": parts,
        "rejected": d["rejected"],
        "log_candidates": d.get("log_candidates", 0),
        "log_mass": d.get("log_partition", 0) - d.get("mode", 0),
        "joined": d.get("joined", 0),
    }


def tables(rows):
    scores = []
    effects = []
    details = []
    sizes = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population")
        solved = [r for r in sub if not r["rejected"]]
        sizes.append(
            {
                "group": g,
                "n": n,
                "solved": len(solved),
                **{
                    k: sum(r["rejected"] == k for r in sub)
                    for k in ("local", "contraction", "length")
                },
                "median_log10_milli": round(
                    float(np.median([r["log_candidates"] for r in solved]))
                    / np.log(10)
                    * 1000
                )
                if solved
                else 0,
                "max_joined": max((r["joined"] for r in solved), default=0),
                "mode_gt_half": sum(r["log_mass"] < np.log(2) for r in solved),
            }
        )
        for k in ARMS:
            s = [r["scores"][k] for r in sub]
            scores.append(
                {
                    "group": g,
                    "method": k,
                    "n": n,
                    **{m: sum(v[m] for v in s) for m in s[0]},
                    **{
                        "solved_" + m: sum(r["scores"][k][m] for r in solved)
                        for m in METRICS
                    },
                }
            )
            for part in PARTS:
                fields = [
                    "old",
                    "wrong",
                    "fixed",
                    "broken",
                    "changed",
                    "under",
                    "over",
                    "supported",
                    "prefers_truth",
                    "prefers_old",
                    "prefers_fixed",
                    "tie",
                ]
                details.append(
                    {
                        "group": g,
                        "method": k,
                        "subset": part,
                        "solved": len(solved),
                        **{
                            m: sum(r["parts"][k][part].get(m, 0) for r in solved)
                            for m in fields
                        },
                    }
                )
        for k in ("height", "local", "shift"):
            delta = np.array(
                [
                    [
                        int(r["scores"]["cover"][m]) - int(r["scores"][k][m])
                        for m in METRICS
                    ]
                    for r in sub
                ]
            )
            stats = (
                cluster([r["group"] for r in sub], delta)
                if g == "all"
                else [{} for _ in METRICS]
            )
            for m, d, c in zip(METRICS, delta.T, stats, strict=True):
                effects.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": m,
                        "gain": int((d > 0).sum()),
                        "loss": int((d < 0).sum()),
                        **{
                            f: c.get(f, "")
                            for f in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    t = {(r["group"], r["method"]): r for r in scores}
    q = t["novel", "cover"]["incidence"]
    gate = {
        "novel": int(
            q >= t["novel", "height"]["incidence"] + 2
            and q > max(t["novel", k]["incidence"] for k in ("local", "shift"))
        )
    }
    for m in ("incidence", "oriented", "named"):
        gate[m] = int(t["all", "cover"][m] >= t["all", "height"][m])
    gate["advance"] = int(all(gate.values()))
    return {
        "cover_count_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("errors", details),
            ("sizes", sizes),
            ("pairs", effects),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    prev = read(root / previous.STUDY / "protocol.json")
    m = read(root / "regional_fit/all/done.json")
    if not (
        cfg["spec"] == digest(pred.SPEC)
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["paired"] == prev["paired"] == digest(paired / "paired.json")
        and prev["refs"] == digest(refs)
        and prev["code"] == digest(Path(previous.__file__))
        and digest(root / "regional_fit/all/done.json") == pred.pred.base.fit.FIT
    ):
        raise ValueError("Changed sources")
    keys = list(map(tuple, m["keys"]))
    search = pred.pred.dec.Search(keys, m["vocab"])
    lookup = {
        (keys[g], int(c)): int(code)
        for g, c, code in zip(search.groups, search.classes, search.codes, strict=True)
    }
    if len(lookup) != int(search.codes.max()) + 1:
        raise ValueError("Changed codes")
    cohort = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": prev["refs"],
        "archives": {
            pred.STUDY: receipt,
            pred.pred.base.STUDY: pred.pred.CONTROL,
            previous.STUDY: GRADE,
        },
        "modules": [
            digest(Path(v.__file__)) for v in (base, pred, pred.store, previous)
        ],
        "helpers": signature(
            (
                "grade_typed_links",
                "grade_conditional_links",
                "score_coupled_images",
                "stitch_topology",
                "cluster_plan_rules",
                "propose_bundle_graphs",
                "score_rule_recovery",
                "anonymous_pattern",
            )
        ),
    }

    def process(i, items, sig):
        return assess(items, sig, cohort[i - 1], lookup)

    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
