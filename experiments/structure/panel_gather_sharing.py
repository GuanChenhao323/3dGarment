"""Assess amount sharing across generated panel stars, including correct commands."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import gather_response as prev
from experiments.structure import panel_gather_groups as alg

STUDY = "panel_gather_sharing"
SPEC = Path("docs/panel-gather-sharing.md")
old = prev.prev
pred = prev.pred


def evaluate(items, sig, ref):
    row, draw, plans = items
    if any(row["input"][k] != sig[k] for k in sig if k != old.STUDY):
        raise ValueError("Different inputs")
    data = old.named(plans["plans"]["global"])
    marks = old.annotated(data, ops=draw["results"]["own"]["codes"]["median"])[1]
    pairs = []
    for a, b, _ in data[1]:
        op = marks[a][2]
        if op[0] == "gather":
            pairs.append((a[0], b[0]) if op[1] else (b[0], a[0]))
    divisions = alg.partitions(pairs)
    result = {
        "eligible": row["eligible"],
        "new": row["new"],
        "partitions": divisions,
        "seams": len(pairs),
    }
    if not row["eligible"]:
        return result
    proof = row["proofs"]["median"]["gather"]
    mapping = {tuple(a): tuple(b) for a, b in proof["map"]}
    grade = old.old.grade
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = old.annotated(target, truth=grade.expected(*grade.reference(ref)))[1]
    rows = []
    ease = True
    for a, b, _ in data[1]:
        u, v = mapping[a], mapping[b]
        p, q = marks[a][2], truth[u][2]
        z = old.quality(p, q)
        if truth[u][0] != v or z < 3 or z != old.quality(marks[b][2], truth[v][2]):
            raise ValueError("Different correspondence")
        if q[0] == "gather":
            rows.append((q[2], q[3], p[2], int(z == 4)))
        elif z != 4:
            ease = False
    baseline = int(ease and all(r[3] for r in rows))
    if len(rows) != len(pairs) or baseline != int(not proof["count"]):
        raise ValueError("Median drift")
    metrics = {}
    witnesses = {}
    for k, part in divisions.items():
        for mode in ("absolute", "relative"):
            name = k + "_" + mode
            stats, values = alg.assess(part, rows, mode == "relative", ease)
            stats["merged"] = int(stats["groups"] < len(divisions["pair"]))
            metrics[name] = stats
            witnesses[name] = values
    for name, r in metrics.items():
        pair = metrics["pair_" + name.split("_")[1]]
        if r["gather"] > pair["gather"]:
            raise ValueError("Non-nested ties")
        r["lost"] = pair["gather"] - r["gather"]
        r["active"] = int(bool(rows)) * r["gather"]
        r["gain"] = int(r["full"] and not baseline)
        r["loss"] = int(baseline and not r["full"])
    return {
        **result,
        "baseline": baseline,
        "ease": int(ease),
        "metrics": metrics,
        "witnesses": witnesses,
    }


def tables(rows):
    seq = [r for r in rows if r["eligible"]]
    if len(seq) != 221 or sum(r["baseline"] for r in seq) != 118:
        raise ValueError("Changed median")
    out = []
    for group, n in (("all", 500), ("new", 32)):
        z = [r for r in seq if group == "all" or r["new"]]
        if group == "new" and (len(z) != n or sum(r["baseline"] for r in z) != 2):
            raise ValueError("Different subset")
        header = {
            "group": group,
            "n": n,
            "directed": len(z),
            "baseline": sum(r["baseline"] for r in z),
            "with_gather": sum(r["seams"] > 0 for r in z),
            "requests": sum(r["seams"] for r in z),
            "ease_ok": sum(r["ease"] for r in z),
        }
        for k, stats in seq[0]["metrics"].items():
            out.append(
                {
                    **header,
                    "method": k,
                    **{
                        field: sum(r["metrics"][k][field] for r in z) for field in stats
                    },
                }
            )
    t = {(r["group"], r["method"]): r for r in out}
    a, b, c = (
        t["all", "pair_absolute"],
        t["all", "small_absolute"],
        t["new", "small_absolute"],
    )
    gain = t["all", "small_relative"]["full"] - b["full"]
    gate = {
        "saved": a["groups"] - b["groups"],
        "lost": b["lost"],
        "new_lost": c["lost"],
        "offset_gain": gain,
        "advance": int(
            b["groups"] * 5 <= a["groups"] * 4
            and b["active"] * 20 >= 19 * a["active"]
            and c["lost"] <= 1
        ),
        "offset": int(gain >= 3),
    }
    return {"panel_gather_sharing.csv": out, "panel_gather_gate.csv": [gate]}


def run(root, paired, refs, full, published):
    cfg = read(root / old.STUDY / "protocol.json")
    if (
        cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["code"] != digest(Path(old.__file__))
    ):
        raise ValueError("Changed source")
    tag = {
        "archives": prev.ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "alg": digest(Path(alg.__file__)),
        "bounds": digest(Path(alg.bound.__file__)),
        "source": digest(root / old.STUDY / "protocol.json"),
        "prev": digest(Path(prev.__file__)),
    }
    if full:
        pred.old.base.check(root / STUDY, "first")
    pop = pred.old.cohort(paired, refs)
    pred.store.stage(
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
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
