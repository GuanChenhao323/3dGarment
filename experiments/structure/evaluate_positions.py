"""Independent signed matching before and after inserting free edges."""

import argparse
import itertools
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
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import assist_join_counts as aid
from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_walk as base
from experiments.structure import free_positions as model
from sewable.gen.stitch_program import compact

METHODS = ("source", *model.ARMS)
AUDIT = "6fcb4d559adec3ae24d8ced7450c3c482e5e09d35a04d95a06e20e9593d2d963"


def gaps(p):
    result = {}
    for k, _, _, mask in model.layout(named(p), p["operations"]):
        inds = [-1] + [i for i, v in enumerate(mask) if v] + [len(mask)]
        result[k] = [b - a - 1 for a, b in itertools.pairwise(inds)]
    return result


def changes(before, after):
    pairs = [(a, b) for p in before for a, b in zip(before[p], after[p], strict=True)]
    return {
        "changed": int(before != after),
        "panels": sum(before[k] != after[k] for k in before),
        "added": sum(max(0, b - a) for a, b in pairs),
        "removed": sum(max(0, a - b) for a, b in pairs),
        "opened": sum(a == 0 < b for a, b in pairs),
        "closed": sum(b == 0 < a for a, b in pairs),
        "new_site": int(any((a == 0) != (b == 0) for a, b in pairs)),
    }


def rows(root, paired, refs, ids):
    files = draw.archives(root, paired)
    folder = root / model.previous.study.STUDY / "grade"
    prior = model.prior.check(folder, model.previous.GRADE)
    if read(folder / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Different labels")
    audit = root / model.previous.STUDY
    af = model.prior.check(audit, AUDIT)
    truth = cohort(paired, refs)
    for i in ids:
        prev = checked(folder, prior, i)
        detail = checked(audit, af, i)
        if detail["input"] != prior[f"case_{i:03d}.json"]:
            raise ValueError("Unpaired choice")
        items = draw.plans(files, i)
        p = items["source"]
        start = gaps(p)
        t = truth[i - 1]
        target = structure(json.loads(t["geometry_text"]))
        annotations = annotated(target, truth=expected(*reference(t)))
        ordered = rings(annotations, True)
        exact = rings(annotations, False)
        scores = {}
        old = prev["scores"]["neighbor"]
        for m, q in items.items():
            hit = aid.score(q, target, ordered, p["actions"])
            if any(hit[k] != old[k] for k in hit if k != "exact" or m == "source"):
                raise ValueError("Signed score changed")
            strict = match(
                rings(annotated(named(q), ops=q["operations"]), False), exact
            )
            if int(strict > 0) != hit["exact"] or (strict == 4 and not hit["full"]):
                raise ValueError("Inconsistent joint correspondence")
            scores[m] = {
                **hit,
                **changes(start, gaps(q)),
                "fallback": q.get("fallback", 0),
                "both": hit["exact"] * hit["full"],
                "common": int(strict == 4),
            }
        yield {
            "rank": i,
            "input": files[1][1][f"case_{i:03d}.json"],
            "scores": scores,
            "new": detail["transfer"]["support"] == "new",
            **{k: prev[k] for k in ("unseen", "novel", "group")},
        }


def decision(summary):
    a = summary["all", "roles"]
    return {
        "role_gain": int(
            all(
                a["exact"] >= summary["all", m]["exact"] + 5
                and a["both"] >= summary["all", m]["both"]
                for m in ("partners", "shuffled")
            )
        ),
        "partners_gain": int(
            summary["all", "partners"]["exact"] > summary["all", "source"]["exact"]
        ),
    }


def tables(result):
    summary = {}
    pairs = []
    metrics = ("exact", "both", "common")
    for tag, n in {**SUPPORT, "new": 89}.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Wrong cohort")
        values = {}
        for m in METHODS:
            records = [r["scores"][m] for r in sub]
            summary[tag, m] = {
                "support": tag,
                "method": m,
                "n": n,
                **aid.grade.totals(records),
            }
            values[m] = np.array([[v[k] for k in metrics] for v in records])
        for a, b in [("roles", m) for m in METHODS if m != "roles"] + [
            ("partners", "source"),
            ("visual", "source"),
        ]:
            delta = values[a] - values[b]
            groups = cluster([r["group"] for r in sub], delta)
            for k, col, ci in zip(metrics, delta.T, groups, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "baseline": b,
                        "metric": k,
                        "gain": int((col > 0).sum()),
                        "loss": int((col < 0).sum()),
                        **{
                            q: ci[q]
                            for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "position_scores.csv": list(summary.values()),
        "position_pairs.csv": pairs,
        "position_gate.csv": [decision(summary)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full run required")
    out = root / model.STUDY / "grade"
    out.mkdir(exist_ok=True)
    base.check(out.parent / "execute", "all")
    stamp = {
        "code": digest(Path(__file__)),
        "prior": model.previous.GRADE,
        "audit": AUDIT,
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
