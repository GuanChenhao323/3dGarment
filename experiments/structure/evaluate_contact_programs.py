"""Check signed orders and instructions without dropping infeasible contact graphs."""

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
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import decode_spatial_contacts as model
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

BLIND = "cce29c1a92b8670c0a72b233109a1f851b7a4318b4b53e9a871bce1c9616884f"
ORACLE = "67d89ee20987724ac7c44227f557575c0c6a8c4a3978862552549cd099364644"
METRICS = (
    "valid",
    "incidence",
    "oriented",
    "initial",
    "exact",
    "kind",
    "direction",
    "full",
    "common",
)
FAIL = ("empty", "infeasible", "live_limit", "over_budget", "node_limit")


def evaluate(v, proposal, target, ordered, exact, expected_hit):
    out = {"graph": expected_hit, **dict.fromkeys((*METRICS, *FAIL), 0)}
    if "failure" in v:
        if v["failure"] not in FAIL:
            raise ValueError("Unknown rejection")
        out[v["failure"]] = 1
        return out
    p = v["source"]
    q = v["partners"]
    if (
        model.x.sizes(named(p)) != model.x.unpack(proposal)
        or model.positions.ranked(named(p)) != model.positions.ranked(named(q))
        or p["operations"] != q["operations"]
    ):
        raise ValueError("Unexpected rewiring")
    a = model.tr.aid.score(p, target, ordered, p["actions"])
    b = model.tr.aid.score(q, target, ordered, p["actions"])
    if a["incidence"] != expected_hit or any(a[k] != b[k] for k in a if k != "exact"):
        raise ValueError("Contact or ordering mismatch")
    z = match(rings(annotated(named(q), ops=q["operations"]), False), exact)
    if int(z > 0) != b["exact"] or (z == 4 and not b["full"]):
        raise ValueError("Different exact score")
    return {**out, **b, "initial": a["exact"], "common": int(z == 4)}


def archives(root, paired):
    folder = root / model.STUDY
    pred = folder / "execute"
    assisted = folder / "oracle"
    gen = root / model.graphs.model.STUDY
    if read(pred / "protocol.json") != model.stamp(paired) or read(
        assisted / "protocol.json"
    ) != {**model.stamp(paired), "blind": BLIND, "grade": model.GRADE}:
        raise ValueError("Changed decoder")
    return [
        (path, model.tr.check(path, receipt))
        for path, receipt in (
            (pred, BLIND),
            (assisted, ORACLE),
            (gen / "execute", model.graphs.GEN),
            (gen / "grade", model.GRADE),
            (root / model.draw.study.STUDY / "grade", model.graphs.prev.prior.DISCRETE),
        )
    ]


def rows(root, paired, refs, ids):
    inputs = archives(root, paired)
    if read(inputs[3][0] / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Reference drift")
    truth = cohort(paired, refs)
    for i in ids:
        p, z, r, g, old = [checked(*a, i) for a in inputs]
        key = f"case_{i:03d}.json"
        if (
            p["input"] != inputs[2][1][key]
            or p["input"] != g["input"]
            or z["input"] != p["input"]
            or old["input"] != r["input"]
            or z["proposed"]
            != {str(j): v for j, v in enumerate(model.candidate_pool(r, g))}
        ):
            raise ValueError("Wrong candidate set")
        t = truth[i - 1]
        target = structure(json.loads(t["geometry_text"]))
        v = annotated(target, truth=expected(*reference(t)))
        order, exact = rings(v, True), rings(v, False)
        scores = {}
        for m in model.ARMS:
            graph = r["graphs"]["combined"][m]
            if graph != p["proposed"][m]:
                raise ValueError("Wrong blind proposal")
            hit = g["data"]["combined"]["scores"][m]["graph"]
            scores[m] = evaluate(p["plans"][m], graph, target, order, exact, hit)
        if any(
            scores["coupled"][k] != old["scores"]["partners"][k]
            for k in (
                "valid",
                "incidence",
                "oriented",
                "exact",
                "kind",
                "direction",
                "full",
                "common",
            )
        ):
            raise ValueError("Different original scores")
        assisted = [
            evaluate(z["plans"][k], proposal, target, order, exact, 1)
            for k, proposal in z["proposed"].items()
        ]
        yield {
            "rank": i,
            "input": inputs[0][1][key],
            "oracle": inputs[1][1][key],
            "scores": scores,
            "assisted": assisted,
            **{k: g[k] for k in ("group", "unseen", "novel")},
        }


def decision(summary, oracle):
    a, b = [summary["all", m] for m in ("local", "unconditional")]
    return {
        "draw": int(any(a[k] - b[k] >= 5 for k in ("oriented", "full"))),
        "change_graph_alone": int(oracle["full"] >= 2),
    }


def tables(result):
    summary = {}
    pairs = []
    transitions = []
    for tag, n in SUPPORT.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        values = {}
        for m in model.ARMS:
            rows = [r["scores"][m] for r in sub]
            summary[tag, m] = {
                "support": tag,
                "method": m,
                "n": n,
                **{k: sum(r[k] for r in rows) for k in rows[0]},
            }
            values[m] = np.array([[r[k] for k in METRICS] for r in rows])
        for a, b in (
            ("local", "unconditional"),
            ("local", "coupled"),
            ("unconditional", "coupled"),
        ):
            delta = values[a] - values[b]
            groups = cluster([r["group"] for r in sub], delta)
            for k, col, ci in zip(METRICS, delta.T, groups, strict=True):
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
        for x in (0, 1):
            for y in (0, 1):
                chosen = [
                    r["scores"]
                    for r in sub
                    if r["scores"]["local"]["graph"] == x
                    and r["scores"]["unconditional"]["graph"] == y
                ]
                for k in ("oriented", "exact", "full", "common"):
                    diff = [r["local"][k] - r["unconditional"][k] for r in chosen]
                    transitions.append(
                        {
                            "support": tag,
                            "local": x,
                            "unconditional": y,
                            "n": len(chosen),
                            "metric": k,
                            "gain": diff.count(1),
                            "loss": diff.count(-1),
                        }
                    )
    rows = [r["assisted"] for r in result if r["novel"]]
    witness = {
        "n": len(rows),
        "candidates": sum(map(len, rows)),
        "rejected": sum(1 - v["valid"] for s in rows for v in s),
        **{k: sum(any(v[k] for v in s) for s in rows) for k in ("graph", *METRICS)},
    }
    if witness["graph"] != 10:
        raise ValueError("Oracle opportunity mismatch")
    return {
        "contact_program_scores.csv": list(summary.values()),
        "contact_program_pairs.csv": pairs,
        "contact_program_changes.csv": transitions,
        "contact_program_ceiling.csv": [witness],
        "contact_program_gate.csv": [decision(summary, witness)],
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
        "blind": BLIND,
        "oracle": ORACLE,
        "refs": digest(refs),
        "parent": model.stamp(paired),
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
