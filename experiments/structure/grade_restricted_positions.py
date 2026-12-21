"""Test joint versus marginal decisions under one frozen sewing plan."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_paired_drawings as evidence
from experiments.structure import paired_positions as model
from sewable.gen.stitch_program import compact

GEN = "b5b251213d9bfc0dfed8b8b2b34331c6356daec3697df020892a6950993bb5ae"


def rows(root, paired, refs, ids):
    folder = root / model.STUDY
    path = folder / "restrict"
    scores = folder / "grade"
    files = draw.study.prior.check(path, GEN)
    labels = draw.study.prior.check(scores, evidence.LABELS)
    if read(scores / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Wrong references")
    truth = cohort(paired, refs)
    for i in ids:
        data = checked(path, files, i)
        g = checked(scores, labels, i)
        if g["input"] != data["input"]:
            raise ValueError("Unpaired images")
        t = truth[i - 1]
        target = annotated(
            structure(json.loads(t["geometry_text"])), truth=expected(*reference(t))
        )
        q = data["plan"]
        strict = match(
            rings(annotated(named(q), ops=q["operations"]), False), rings(target, False)
        )
        y = {
            m: [g["scores"][m][k] for k in ("exact", "common")]
            for m in ("joint", "separate")
        }
        y["restricted"] = [int(strict > 0), int(strict == 4)]
        if (not data["outside"] and y["restricted"] != y["separate"]) or (
            data["same"] and y["restricted"] != y["joint"]
        ):
            raise ValueError("Unchanged choice scored differently")
        yield {
            "rank": i,
            "scores": y,
            "same": data["same"],
            "outside": data["outside"],
            "input": files[f"case_{i:03d}.json"],
            "group": g["group"],
        }


def tables(rows):
    out = []
    for tag in ("all", "outside", "inside"):
        sub = [r for r in rows if tag == "all" or r["outside"] == int(tag == "outside")]
        for a, b in (("joint", "restricted"), ("restricted", "separate")):
            x, y = (np.array([r["scores"][m] for r in sub]) for m in (a, b))
            d = x - y
            intervals = cluster([r["group"] for r in sub], d)
            for j, metric in enumerate(("exact", "common")):
                out.append(
                    {
                        "support": tag,
                        "method": a,
                        "baseline": b,
                        "metric": metric,
                        "n": len(sub),
                        "same_as_joint": sum(r["same"] for r in sub),
                        "after": int(x[:, j].sum()),
                        "before": int(y[:, j].sum()),
                        "gain": int((d[:, j] > 0).sum()),
                        "loss": int((d[:, j] < 0).sum()),
                        **{
                            k: intervals[j][k]
                            for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {"restricted_positions.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full run required")
    out = root / model.STUDY / "restricted_grades"
    out.mkdir(exist_ok=True)
    base.check(out.parent / "restrict", "all")
    stamp = {
        "code": digest(Path(__file__)),
        "prior": evidence.LABELS,
        "gen": GEN,
        "refs": digest(refs),
        "parent": draw.protocol(paired),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
