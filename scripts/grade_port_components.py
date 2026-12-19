"""Audit the blind connected changes and the separate reference-selected menus."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_components import ARMS, BLIND, POOLS, SPEC
from draw_port_stream import checked
from grade_typed_links import METRICS, SUPPORT, diagnostic
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

PAPER = ("both", "incidence", "oriented", "ordered", "named")
FIELDS = (*METRICS, "ordered", "named")
METHODS = (*BLIND, *("pool_" + k for k in POOLS))


def evaluate(row, old, check, ref):
    target = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    sewn = rings(annotated(target, truth=truth), True)
    results = {}
    for arm in ARMS:
        r = row["runs"][arm]
        reader = "mode" if arm == "marginal" else "operations"
        details = []
        for v in r["plans"]:
            data = named(v)
            z = compare(data, target)
            level = (
                match(rings(annotated(data, ops=v[reader]), True), sewn)
                if z["oriented"]
                else 0
            )
            diag = diagnostic(v, truth)[reader]
            if (level > 0) != bool(z["oriented"]):
                raise ValueError("Order mismatch")
            details.append(
                {
                    **{k: z[k] for k in METRICS},
                    "ordered": int(level == 4),
                    "named": diag["full_rule"],
                }
            )
        before = details[0]
        orig = check["results"][arm + "_1212"]
        if (
            any(before[k] != old["scores"][arm][k] for k in METRICS)
            or before["ordered"] != int(orig["sewn"] == 4)
            or before["named"] != orig["named"]
        ):
            raise ValueError("Original verification drift")
        scores = {}
        for method in METHODS:
            multi = method.startswith("pool_")
            ids = r["menus"][method[5:]] if multi else [r["single"][method]]
            if (multi and (ids[0] != 0 or len(ids) > 4)) or len(set(ids)) != len(ids):
                raise ValueError("Bad menu")
            best = {k: max(details[j][k] for j in ids) for k in FIELDS}
            if (
                old["novel"]
                and method in ("whole", "pool_whole")
                and best["incidence"] > before["incidence"]
            ):
                raise ValueError("Unseen graph in training")
            scores[method] = dict(
                **best,
                size=len(ids),
                edits=sum(j != 0 for j in ids),
                partial=sum(r["records"][j].get("split", 0) for j in ids),
            )
        results[arm] = {"scores": scores, "details": details, "stats": r["stats"]}
    return results


def tables(rows, first):
    scores = []
    effects = []
    search = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Wrong denominator")
        if not g:
            continue
        for arm in ARMS:
            cases = [r["results"][arm] for r in g]
            here = {"support": tag, "arm": arm, "n": len(g)}
            search.append(
                {
                    **here,
                    **{
                        k: sum(r["stats"].get(k, 0) for r in cases)
                        for k in (
                            "same",
                            "events",
                            "parts",
                            "whole",
                            "same_graph",
                            "global",
                            "local_ok",
                            "whole_ok",
                        )
                    },
                }
            )
            vals = [r["scores"] for r in cases]
            for method in METHODS:
                z = {k: sum(v[method][k] for v in vals) for k in vals[0][method]}
                if (
                    z["valid"] != len(g)
                    or not z["ordered"] <= z["oriented"] <= z["incidence"] <= z["both"]
                ):
                    raise ValueError("Lost attempts")
                scores.append(dict(**here, method=method, **z))
                if first or method not in BLIND[1:]:
                    continue
                delta = np.array(
                    [[v[method][k] - v["base"][k] for k in PAPER] for v in vals]
                )
                pooled = cluster([r["group"] for r in g], delta)
                for k, x, (m, lo, hi), q in zip(
                    PAPER, delta.T, interval(delta), pooled, strict=True
                ):
                    effects.append(
                        dict(
                            **here,
                            method=method,
                            metric=k,
                            gain=int(sum(x > 0)),
                            loss=int(sum(x < 0)),
                            delta_ppm=m,
                            lo_ppm=lo,
                            hi_ppm=hi,
                            groups=q["groups"],
                            group_lo=q["lo_ppm"],
                            group_hi=q["hi_ppm"],
                        )
                    )
    out = {"portedit_scores.csv": scores, "portedit_search.csv": search}
    if not first:
        out["portedit_effects.csv"] = effects
    return out


def run(root, paired, refs, first, published):
    private(root)
    folder = root / "port_components"
    m, f = inputs(folder, "all", "draw_port_components")
    orig = root / "typed_grade"
    prior, idx = inputs(orig, "all", "grade_typed_links")
    orders = root / "ordered_instructions"
    info, files = inputs(orders, "all", "audit_ordered_instructions")
    if (
        m["spec"] != digest(SPEC)
        or not m["origin"] == info["inputs"]["typed_draw"] == prior["draw"]
        or not m["paired"] == info["paired"] == digest(paired / "paired.json")
        or not prior["refs"] == info["refs"] == digest(refs)
    ):
        raise ValueError("Changed cohort")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": signature(
            (
                "draw_port_components",
                "grade_typed_links",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_prefix_beam",
                "audit_sewn_order",
                "stitch_topology",
                "score_coupled_images",
                "score_stitch_program",
                "score_rule_recovery",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
        "spec": digest(SPEC),
        "refs": info["refs"],
        "paired": info["paired"],
        "origin": [digest(p / "all/done.json") for p in (folder, orig, orders)],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        draw = checked(folder, f, i)
        old = checked(orig, idx, i)
        check = checked(orders, files, i)
        if not draw["input"] == old["input"][0] == check["input"][0] or any(
            old[k] != check[k] for k in ("unseen", "novel")
        ):
            raise ValueError("Wrong case")
        rows.append(
            {
                "rank": i,
                "input": [d[name] for d in (f, idx, files)],
                **{k: old[k] for k in ("group", "unseen", "novel")},
                "results": evaluate(draw, old, check, truth[i - 1]),
            }
        )
        if i % 100 == 0:
            print(i, flush=True)
    data = tables(rows, first)
    out = root / "port_component_grade"
    if not published:
        seal(out, meta, rows, first, data)
    part = "first" if first else "all"
    a, b = inputs(out, part, Path(__file__).stem)
    if a != meta or any(
        checked(out, b, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Score drift")
    for k, t in data.items():
        path = out / part / k
        if (
            render(t) != path.read_bytes()
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed summary")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
