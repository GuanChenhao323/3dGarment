"""Rebuild the coordinate comparison and swap selection and execution independently."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from draw_port_stream import checked
from predict_stitch_program import digest, read

from experiments.structure import grade_alternative as grade
from experiments.structure import replay_placement_choice as study

GRADE = "c27c1d88293268e645cc88ce033656e8e5e47e6579a734948807228b2aa63208"
CHOICE = "9fdc002746ee667de04c989eed1043ca74eb00e4c7eecfb178eee23c5f00cb7a"
SELECTORS = (*grade.RULES, "reverse", "shift")
METRICS = grade.METRICS
PAIRS = [("program", "program", k, "program") for k in SELECTORS[1:]] + [
    (k, "program", k, r) for k in grade.RULES for r in ("mode", "equal")
]


def validated(root, paired, refs):
    path = root / grade.STUDY
    grade_src = grade.old.verify(path, GRADE)
    choice = grade.old.verify(root / study.STUDY, CHOICE)
    direct = grade.old.verify(root / grade.model.STUDY, grade.DRAW)
    if read(path / "protocol.json") != grade.protocol(paired, refs) or read(
        choice[0] / "protocol.json"
    ) != study.protocol(paired):
        raise ValueError("Protocol mismatch")
    rows = []
    for a in grade.audit.validated(root, paired, refs):
        i = a["rank"]
        p = checked(*grade_src, i)
        c = checked(*choice, i)
        if (
            p["input"] != c["input"]
            or p["input"] != direct[1][f"case_{i:03d}.json"]
            or p["scores"]["free"] != a["scores"]["coupled"]
        ):
            raise ValueError("Unpaired decisions")
        if p["source"] != digest(path / "protocol.json") or c["source"] != digest(
            choice[0] / "protocol.json"
        ):
            raise ValueError("Stale decisions")
        grade.old.check(p["scores"]["direct"], a["discrete"]["coupled"]["exact"])
        if any(
            p["choice"][k] != c["choice"][k]
            or p["scores"]["select"][k] != p["scores"][grade.HEADS[c["choice"][k]]][k]
            for k in grade.RULES
        ):
            raise ValueError("Prior selection drift")
        rows.append({**p, "blind": c["choice"]})
    for name, t in grade.tables(rows).items():
        for folder in (path / "all", Path("reports")):
            if render(t) != (folder / name).read_bytes():
                raise ValueError("Stale table")
    for j, p in enumerate(rows):
        p["blind"]["shift"] = rows[(j + 1) % len(rows)]["blind"]["program"]
    return rows


def decision(scores):
    p = scores["all", "program", "program"]
    return {
        "advantage": int(
            p["joint"]
            >= max(
                scores["all", m, "program"]["joint"] for m in ("equal", "mode", "shift")
            )
            + 5
            and p["verified"] >= scores["all", "mode", "program"]["verified"]
        )
    }


def tables(result):
    totals = {}
    pairs = []
    for tag, n in grade.GROUPS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Cohort drift")
        values = {}
        for m in SELECTORS:
            for k in grade.RULES:
                t = [r["scores"][grade.HEADS[r["blind"][m]]][k] for r in rows]
                v = {w: sum(x[w] for x in t) for w in grade.grade.FIELDS}
                v["peak_um"] = max(x["peak_um"] for x in t)
                for w in ("iou_ppm", "f1_ppm"):
                    v[w] = round(v[w] / n)
                totals[tag, m, k] = {
                    "support": tag,
                    "selector": m,
                    "rule": k,
                    "n": n,
                    "direct": sum(r["blind"][m] for r in rows),
                    "different": sum(
                        r["blind"][m] != r["blind"]["program"] for r in rows
                    ),
                    **v,
                }
                values[m, k] = np.array([[x[w] for w in METRICS] for x in t])
        for m, k, b, h in PAIRS:
            diff = values[m, k] - values[b, h]
            scale = np.array([1e6 if w.endswith("_ppm") else 1 for w in METRICS])
            ci = cluster([r["group"] for r in rows], diff / scale)
            for metric, col, stat in zip(METRICS, diff.T, ci, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "selector": m,
                        "rule": k,
                        "baseline": b,
                        "other_rule": h,
                        "metric": metric,
                        "rise": int((col > 0).sum()),
                        "fall": int((col < 0).sum()),
                        **{
                            w: stat[w]
                            for w in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "placement_cross.csv": list(totals.values()),
        "placement_cross_pairs.csv": pairs,
        "placement_cross_gate.csv": [decision(totals)],
    }


def run(root, paired, refs, published):
    for name, table in tables(validated(root, paired, refs)).items():
        path = Path("reports", name)
        if published:
            if render(table) != path.read_bytes():
                raise ValueError("Crossed scores drift")
        else:
            print(name)
            print(render(table).decode("ascii"), end="")
    if published:
        print("Verified all 500 choices and four placement tables", CHOICE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
