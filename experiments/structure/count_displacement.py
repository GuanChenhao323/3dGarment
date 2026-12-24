"""Reconcile displaced signed witnesses against the cheapest plan at the same stitch count."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from experiments.structure import audit_novel_counts as old
from experiments.structure import count_frontier as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_count_frontier as grade

STUDY = "count_displacement"
SPEC = Path("docs/count-displacement.md")
CONTROLS = ("original", "degree")
LEVELS = (
    "absent",
    "count",
    "both",
    "degrees",
    "neighbors",
    "graph",
    "cyclic",
    "signed",
)
TOL = 1e-5


def profile(data):
    sizes, seams = data
    near = {k: Counter() for k in sizes}
    for a, b, _ in seams:
        near[a[0]][b[0]] += 1
        near[b[0]][a[0]] += 1
    deg = {k: sum(v.values()) for k, v in near.items()}
    keys = sorted(
        (deg[i], v[i] // 2, sorted((deg[j], m) for j, m in v.items() if j != i))
        for i, v in near.items()
    )
    return sorted(deg.values()), keys


def classify(item, prev, target, reference):
    plan = item["candidate"]
    data = old.shape(plan["actions"])
    scores = old.compare(data, target)
    if any(
        scores[k] != prev[q]
        for k, q in (
            ("stitches", "stitches"),
            ("both", "both"),
            ("incidence", "graph"),
            ("oriented", "sewn"),
            ("exact", "exact"),
        )
    ):
        raise ValueError("Different structural evaluation")
    deg, nbr = profile(data)
    flags = [
        scores["stitches"],
        scores["both"],
        deg == reference[0],
        nbr == reference[1],
        scores["incidence"],
        scores["sewn_order"],
        scores["oriented"],
    ]
    if flags != sorted(flags, reverse=True) or not math.isfinite(plan["fine"]):
        raise ValueError("Non-nested profile")
    return sum(flags), plan["fine"]


def transition(before, after, stop):
    a = max(d for d, c in before)
    b = max(d for d, c in after)
    if sum(d > 0 for d, c in after) > 1:
        raise ValueError("Duplicate correct count")
    loss = "none"
    if a == 7 and b != 7:
        if b == 0:
            loss = stop
        else:
            (cost,) = [c for d, c in after if d > 0]
            diff = min(c for d, c in before if d == 7) - cost
            if diff < -TOL:
                raise ValueError("Cheaper feasible signed witness")
            loss = "strict" if diff > TOL else "tie"
    return {"before": a, "after": b, "loss": loss}


def audit(items, sig, ref):
    g, new, orig = items
    if g["input"][0] != sig[1] or g["input"][2] != sig[2] or new["input"][1] != sig[2]:
        raise ValueError("Stale proposals")
    target = old.structure(json.loads(ref["geometry_text"]))
    reference = profile(target)
    levels = {}
    for k in (*CONTROLS, "distinct"):
        raw = (new if k == "distinct" else orig["outputs"][k])["items"]
        levels[k] = [
            classify(p, q, target, reference)
            for p, q in zip(raw, g["outputs"][k]["items"], strict=True)
        ]
    return {
        **{k: g[k] for k in ("miss", "unseen", "novel")},
        **{k: transition(levels[k], levels["distinct"], g["stop"]) for k in CONTROLS},
    }


def tables(rows):
    flows = []
    decisions = []
    for group, n in grade.GROUPS:
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Subgroup changed")
        for key in CONTROLS:
            cells = Counter((r[key]["before"], r[key]["after"]) for r in sub)
            for (a, b), count in sorted(cells.items()):
                flows.append(
                    {
                        "group": group,
                        "against": key,
                        "before": LEVELS[a],
                        "after": LEVELS[b],
                        "n": count,
                    }
                )
            loss = Counter(r[key]["loss"] for r in sub)
            losses = sum(v for (a, b), v in cells.items() if a == 7 and b != 7)
            kinds = {
                k: loss[k]
                for k in (
                    "width",
                    "node_limit",
                    "solution_limit",
                    "exhausted",
                    "tie",
                    "strict",
                )
            }
            if sum(kinds.values()) != losses:
                raise ValueError("Unexplained displacement")
            decisions.append(
                {
                    "group": group,
                    "against": key,
                    "n": n,
                    "gain": sum(v for (a, b), v in cells.items() if a != 7 and b == 7),
                    "loss": losses,
                    "gain_new_total": cells[0, 7],
                    "lost_total": cells[7, 0],
                    "new_count": sum(
                        v for (a, b), v in cells.items() if a == 0 and b > 0
                    ),
                    **kinds,
                    "majority": int(2 * loss["strict"] > losses),
                }
            )
    return {"displacement_flows.csv": flows, "displacement_counts.csv": decisions}


def verify(out, path):
    with path.open(encoding="ascii", newline="") as f:
        records = {
            (r["group"], r["against"]): r
            for r in csv.DictReader(f)
            if r["metric"] == "sewn"
        }
    for r in out["displacement_counts.csv"]:
        prior = records[r["group"], r["against"]]
        if any(
            int(prior[k]) != r[k]
            for k in ("n", "gain", "loss", "gain_new_total", "lost_total")
        ):
            raise ValueError("Transition totals disagree with grades")


def run(root, paired, refs, published):
    old.private(root)
    parent = root / grade.STUDY
    source = root / src.STUDY
    controls = "degree_coverage/predict"
    stamp = old.read(parent / "protocol.json")
    archives = {
        grade.STUDY: old.digest(parent / "all/done.json"),
        src.STUDY: old.digest(source / "all/done.json"),
        controls: grade.BASE[controls],
    }
    if (
        stamp["archives"] != {src.STUDY: archives[src.STUDY], **grade.BASE}
        or stamp["code"] != old.digest(Path(grade.__file__))
        or stamp["spec"] != old.digest(grade.SPEC)
        or stamp["refs"] != old.digest(refs)
        or stamp["paired"] != old.digest(paired / "paired.json")
    ):
        raise ValueError("Wrong parent")
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    tag = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": stamp["paired"],
        "refs": stamp["refs"],
        "helpers": model.signature(
            (
                "score_prefix_beam",
                "audit_sewn_order",
                "score_anonymous_beam",
                "stitch_topology",
            )
        ),
    }
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", tag)
    if old.read(out / "protocol.json") != tag:
        raise ValueError("Changed inputs")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append({"rank": i, "input": sig, **audit(items, sig, cohort[i - 1])})
        extra = tables(rows) if n == 500 else None
        if extra:
            verify(extra, parent / "all/count_frontier_pairs.csv")
        model.save(out, part, rows, published, extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
