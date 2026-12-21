"""Measure constrained panel-assignment costs on two unprojected readouts."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from agreed_rematching import rematch
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from ordered_correspondence import EPS, minima
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_alternative as prior
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact, expand

STUDY = "placement_costs"
SPEC = Path("docs/placement-costs.md")
HEADS = ("free", "direct")


def measure(record, ref):
    if record["drawing"]["status"] != "ok":
        return None
    data = record["drawing"]["geometry"]
    p = parse_output(compact(data), "geometry")[0]
    src = structure(data)
    gt, graph = reference(ref)
    truth = expected(gt, graph)
    geometry = rematch(p, gt, graph)
    codes = record["rules"]["program"]
    ops = expand(data, codes)
    a = rings(annotated(src, ops=codes), False)
    b = rings(
        annotated(structure(json.loads(ref["geometry_text"])), truth=truth), False
    )
    (sg, sm), (cg, cm), fixed = minima(a, b, geometry)

    def grade(tr):
        return score(truth, data["stitches"], ops, tr)["all"]

    orig = grade(geometry["after"])
    pairs = [
        (u, v, float(geometry["cost"][geometry["source"][u], geometry["target"][v]]))
        for u, v in sm.items()
    ]
    alt = grade(
        intent_transfer(p, gt, graph, matching={"pairs": pairs})[1]["per_stitch"]
    )
    return {
        "original": geometry["panels"],
        "structure": sm,
        "program": cm,
        "gap": sg,
        "full_gap": cg,
        "same": int(fixed is not None),
        "changed": sum(v != geometry["panels"][u] for u, v in sm.items()),
        "complete": orig["complete"],
        "initial": orig["full_rule"],
        "replay": alt["full_rule"],
    }


def compare(a, b):
    if b is None:
        return "rejected"
    if a["gap"] <= EPS:
        return "new" if b["gap"] > EPS else "both_zero"
    if b["gap"] <= EPS:
        return "removed"
    d = b["gap"] - a["gap"]
    return "tied" if abs(d) <= EPS else "smaller" if d < 0 else "larger"


def rows(root, paired, refs, ids):
    folder = root / prior.model.STUDY
    if read(folder / "protocol.json") != prior.model.stamp(paired):
        raise ValueError("Prediction drift")
    new = prior.old.verify(folder, prior.DRAW)
    src = prior.model.archive.archives(root, paired)
    truth = cohort(paired, refs)
    for a in prior.audit.validated(root, paired, refs):
        i = a["rank"]
        if i not in ids:
            continue
        entry = checked(*new, i)
        out = {"rank": i, "direct": new[1][f"case_{i:03d}.json"]}
        if a["discrete"]["coupled"]["common"]:
            f, files = prior.model.archive.source(src, i)
            if files != entry["input"]:
                raise ValueError("Unpaired")
            d = entry["entry"]
            if d["drawing"]["status"] == "ok" and (
                d["rules"] != f["rules"]
                or not prior.model.same_boundary(
                    d["drawing"]["geometry"], f["drawing"]["geometry"]
                )
            ):
                raise ValueError("Changed plan")
            x = measure(f, truth[i - 1])
            y = measure(d, truth[i - 1])
            z = a["scores"]["coupled"]["program"]
            if x["complete"] != z["complete"] or x["initial"] != z["full_rule"]:
                raise ValueError("Geometric drift")
            out.update(
                scores={"free": x, "direct": y},
                unmatched=1 - x["complete"],
                transition=compare(x, y),
            )
        yield out


def tables(rows):
    results = []
    shifts = []
    for tag, n in (("common", 78), ("unmatched", 10)):
        group = [
            r for r in rows if "scores" in r and (tag == "common" or r["unmatched"])
        ]
        if len(group) != n:
            raise ValueError("Cohort drift")
        for m in HEADS:
            v = [r["scores"][m] for r in group if r["scores"][m] is not None]
            gaps = [x["gap"] for x in v if x["gap"] > EPS]
            results.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    "valid": len(v),
                    "positive": len(gaps),
                    "median_um": round(1000 * median(gaps)) if gaps else 0,
                    "max_um": round(1000 * max(gaps, default=0)),
                    "premium": sum(x["full_gap"] > x["gap"] + EPS for x in v),
                    **{
                        k: sum(x[k] for x in v)
                        for k in ("same", "changed", "complete", "initial", "replay")
                    },
                }
            )
        pairs = [
            (r["scores"]["free"], r["scores"]["direct"])
            for r in group
            if r["scores"]["direct"] is not None
        ]
        shifts.append(
            {
                "support": tag,
                "n": n,
                **{
                    t: sum(r["transition"] == t for r in group)
                    for t in (
                        "rejected",
                        "new",
                        "both_zero",
                        "removed",
                        "tied",
                        "smaller",
                        "larger",
                    )
                },
                "direct_to_free": sum(
                    y["original"] == x["structure"] for x, y in pairs
                ),
                "free_to_direct": sum(
                    x["original"] == y["structure"] for x, y in pairs
                ),
            }
        )
    return {"placement_costs.csv": results, "placement_conflicts.csv": shifts}


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "heads": prior.protocol(paired, refs),
        "helpers": signature(
            (
                "ordered_correspondence",
                "agreed_rematching",
                "audit_ordered_instructions",
                "score_rule_recovery",
            )
        ),
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, refs)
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
        if i % 50 == 0:
            print(i, flush=True)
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
