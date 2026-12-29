"""Whole-program checks on frozen generated layouts, with two reference-assisted bounds."""

import argparse
import json
from pathlib import Path

import anonymous_pattern as anon
import numpy as np
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature

from experiments.structure import predict_program_mixture as pred
from experiments.structure import tuple_signed as signed
from experiments.structure.grade_supervision import paired as intervals

STUDY = "shared_program_grade"
FIXED = "0ef1bffd2495e80b9ba0a3494e78ba44235095ea243edf72506400e39d544f4c"
ARMS = signed.ARMS
LEVELS = {"kind": 2, "role": 3, "full": 4}
READERS = ("original", "lookup", "independent", "marginal", "shared", "whole", "switch")
COMPONENTS = tuple(f"branch{i}" for i in range(4))
store = pred.store


def layout(plan):
    t = plan["actions"]
    states = anon.context(t)
    sizes = {
        anon.name(p): k
        for (p, k, _, _), v in zip(states, t, strict=True)
        if v in (anon.NEXT, anon.END)
    }
    return sizes, [(tuple(a), tuple(b), f) for a, b, f in plan["stitches"]]


def compare(parts, b, m):
    a = parts["original"]
    errors = {(k, level): [] for k in (*parts, "switch") for level in LEVELS}
    for u, t in sorted(m.items()):
        v = a[u][1]
        if v is None or u > v:
            continue
        marks = {k: signed.quality(z[u][3], b[t][3]) for k, z in parts.items()}
        marks["switch"] = max(marks[k] for k in (*COMPONENTS, "marginal"))
        for k, g in marks.items():
            for level, minimum in LEVELS.items():
                if g < minimum:
                    errors[k, level].append(u)
    return errors


def audit(data, programs, target):
    readers = {
        k: signed.rings(signed.annotated(data, ops=v), True)
        for k, v in programs.items()
    }
    n = len(target)
    costs = {
        (k, l): np.full((n, n), np.inf) for k in (*readers, "switch") for l in LEVELS
    }
    witness = {}
    for i, a in enumerate(readers["original"]):
        parts = {k: v[i] for k, v in readers.items()}
        for j, b in enumerate(target):
            if len(a) != len(b):
                continue
            for t in sorted(b):
                m = signed.distance.extend(a, b, min(a), t)
                if m is None:
                    continue
                for k, f in compare(parts, b, m).items():
                    if len(f) < costs[k][i, j]:
                        costs[k][i, j] = len(f)
                        witness[k, i, j] = (m, f)
    result = {}
    for k, matrix in costs.items():
        ii, jj = linear_sum_assignment(matrix)
        selected = [witness[k, i, j] for i, j in zip(ii, jj, strict=True)]
        mapping = sorted(t for d, _ in selected for t in d.items())
        bad = sorted(t for _, q in selected for t in q)
        if len(bad) != matrix[ii, jj].sum():
            raise ValueError("Invalid witness")
        result.setdefault(k[0], {})[k[1]] = {
            "cost": len(bad),
            "bad": bad,
            "map": mapping,
        }
    result["whole"] = {
        l: min(
            (result[k][l] for k in (*COMPONENTS, "marginal")), key=lambda v: v["cost"]
        )
        for l in LEVELS
    }
    return result


def evaluate(items, sig, ref):
    row, previous, new, original = items
    if any(
        row["input"][k] != sig[k] or previous["input"][k] != sig[k]
        for k in pred.ARCHIVES
    ):
        raise ValueError("Source substitution")
    gt = signed.structure(json.loads(ref["geometry_text"]))
    truth = signed.old.expected(*signed.old.reference(ref))
    target = signed.rings(signed.annotated(gt, truth=truth), True)
    key = signed.sewn(gt, True)
    result = {}
    change = {}
    for arm in ARMS:
        plan = (original if arm == "height" else new)["plans"][arm]
        out = row["predictions"][arm]
        data = layout(plan)
        options = [out["marginal"], *out["components"]]
        if out["shared"] != options[out["chosen"]] or out["chosen"] != int(
            np.argmax(out["log_mass"])
        ):
            raise ValueError("Changed decision")
        change[arm] = {
            "different": int(out["shared"] != out["marginal"]),
            "unique": len({signed.old.compact(p) for p in options}),
            "chosen": out["chosen"],
        }
        ok = signed.sewn(data, True) == key
        if ok != (arm in previous["matches"]):
            raise ValueError("Changed structural grade")
        if not ok:
            continue
        inputs = {
            "original": plan["operations"],
            "lookup": plan["mode"],
            **{k: out[k] for k in ("independent", "marginal", "shared")},
            **dict(zip(COMPONENTS, out["components"], strict=True)),
        }
        a = audit(data, inputs, target)
        base = previous["matches"][arm]["costs"]
        if (
            any(a["original"][k]["cost"] != base[k] for k in LEVELS)
            or a["lookup"]["full"]["cost"] != base["lookup"]
        ):
            raise ValueError("Signed distance drift")
        for l in LEVELS:
            if (
                not a["switch"][l]["cost"]
                <= a["whole"][l]["cost"]
                <= a["shared"][l]["cost"]
            ):
                raise ValueError("Non-nested")
        result[arm] = a
    return {
        **{k: previous[k] for k in ("group", "novel", "unseen", "stitches")},
        "results": result,
        "change": change,
    }


def tables(rows):
    totals = {}
    paired = []
    choices = []
    for g, n in signed.old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Support drift")
        for arm in ARMS:
            edits = [r["results"][arm] for r in seq if arm in r["results"]]
            choices.append(
                {
                    "group": g,
                    "arm": arm,
                    "n": n,
                    **{
                        k: sum(r["change"][arm][k] for r in seq)
                        for k in ("different", "unique")
                    },
                    **{
                        f"select_{i}": sum(r["change"][arm]["chosen"] == i for r in seq)
                        for i in range(5)
                    },
                }
            )
            for k in READERS:
                totals[g, arm, k] = {
                    "group": g,
                    "arm": arm,
                    "reader": k,
                    "n": n,
                    "signed": len(edits),
                    "seams": sum(r["stitches"] for r in seq if arm in r["results"]),
                    **{l: sum(z[k][l]["cost"] == 0 for z in edits) for l in LEVELS},
                    **{
                        "edits_" + l: sum(z[k][l]["cost"] for z in edits)
                        for l in LEVELS
                    },
                }
            for ctrl in ("independent", "original", "marginal", "lookup"):
                values = []
                for r in seq:
                    z = r["results"].get(arm)
                    values.append(
                        [
                            int(z["shared"][l]["cost"] == 0)
                            - int(z[ctrl][l]["cost"] == 0)
                            if z
                            else 0
                            for l in LEVELS
                        ]
                    )
                paired.extend(
                    {"group": g, "arm": arm, "control": ctrl, **t}
                    for t in intervals(seq, tuple(LEVELS), values)
                )
    h = totals["all", "height", "shared"]
    o = totals["all", "height", "original"]
    full = int(
        h["full"] >= 5 + max(o["full"], totals["all", "height", "independent"]["full"])
        and h["role"] >= o["role"]
    )
    return {
        "mixture_scores.csv": list(totals.values()),
        "mixture_pairs.csv": paired,
        "mixture_choices.csv": choices,
        "mixture_gate.csv": [
            {
                "full": full,
                **{
                    a: int(
                        any(
                            r["higher"] and r["delta"] >= 0
                            for r in paired
                            if r["arm"] == a
                            and r["control"] == "original"
                            and r["group"] == "novel"
                            and r["metric"] == "full"
                        )
                    )
                    for a in ARMS
                },
            }
        ],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    prev = read(root / signed.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(pred.__file__))
        or cfg["archives"] != pred.ARCHIVES
        or prev["code"] != digest(Path(signed.__file__))
        or cfg["paired"] != prev["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
        or prev["refs"] != digest(refs)
    ):
        raise ValueError("Protocol drift")
    tag = {
        "archives": {pred.STUDY: archive, signed.STUDY: FIXED, **pred.ARCHIVES},
        "spec": digest(pred.train.SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": prev["refs"],
        "modules": [
            digest(Path(m.__file__)) for m in (pred, signed, signed.distance, store)
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_sewn_order",
                "anonymous_pattern",
                "score_stitch_program",
                "score_rule_recovery",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
