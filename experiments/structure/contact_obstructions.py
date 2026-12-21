"""Explain post-alignment failures without replacing the geometric evaluation."""

import argparse
import json
from pathlib import Path

import torch
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from guard_cut_geometry import failures
from minimum_seam_radius import isolated
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import structure

from experiments.structure import check_contact_drawings as audit
from experiments.structure import evaluate_walk as base
from sewable.eval.metrics import match_edges, panel_iou_cd
from sewable.gen.stitch_program import compact, expand

old = audit.replay.study.previous
SPEC = Path("docs/contact-obstructions.md")
STUDY = "contact_obstructions"
ARMS = ("coupled", "local")
TASKS = ("predicted", "reference", "both")
OUTCOMES = ("outside", "correspondence", "tolerance", "later", "passed")
BLOCKS = ("endpoint", "direction", "coupled", "feasible")


def radius(p, ops):
    moving, fixed = isolated(p, ops, 10.0)
    sol = optimize(p, ops, turn=True, hard=True)
    fits = False
    detail = {}
    if sol is not None:
        q = restore(p, sol)
        err = max(residual(q, op) for op in ops)
        peak = displacement(p, q)
        if peak > sol["radius"] + 1e-5 or err > 3.00001:
            raise ValueError("Invalid witness")
        fits = sol["radius"] <= 10.000001
        detail = {"peak": peak, "error": err, "cut": int(bool(failures(q)))}
    if fits and fixed:
        raise ValueError("Bound contradicts solution")
    condition = (
        "endpoint"
        if moving
        else "direction"
        if fixed
        else "feasible"
        if fits
        else "coupled"
    )
    return {
        "first": condition,
        "moving": moving,
        "fixed": fixed,
        "solution": sol,
        "blocked": [ops[j][0] for j in moving],
        **detail,
    }


def rotation(perm, n):
    return len(perm) == n and all(perm[i] == (perm[0] + i) % n for i in range(n))


def mapped(data, perm):
    sizes, links = data
    if set(perm) != set(sizes) or len(set(perm.values())) != len(sizes):
        raise ValueError("Not a panel bijection")

    def tr(e):
        return perm[e[0]], e[1]

    return {perm[k]: v for k, v in sizes.items()}, [
        (tr(a), tr(b), x) for a, b, x in links
    ]


def assess(r, ref, z):
    d = r["drawing"]
    obj = d["geometry"]
    gt, truth = reference(ref)
    b, t, p = grade(d, gt, truth, None)
    if any(
        b[k] != z["raw"][k]
        for k in ("matched", "complete", "over", "iou_ppm", "f1_ppm")
    ):
        raise ValueError("Initial mismatch")
    a = z["program"]
    pred = expand(obj, r["rules"]["program"])
    q = restore(p, **r["solutions"]["program"]["step"])
    target = t["ops"]
    if (
        int(all(residual(q, o) <= 3 for o in pred)) != a["self_pass"]
        or sum(residual(q, o) > 3 for o in target) != a["over"]
    ):
        raise ValueError("Changed solution")
    if not b["complete"]:
        pairings = panel_iou_cd(p, gt)["matching"]["pairs"]
        perm = {k: v for k, v, _ in pairings}
        geom = structure(obj)
        y = rings(
            annotated(
                structure(json.loads(ref["geometry_text"])), truth=expected(gt, truth)
            ),
            False,
        )

        def value(graph, fixed):
            return match(
                rings(annotated(graph, ops=r["rules"]["program"]), False), y, fixed
            )

        if value(geom, False) != 4:
            raise ValueError("Cyclic match drift")
        level = value(mapped(geom, perm), True)
        broken = []
        for k, v in perm.items():
            edge = match_edges(p.panels[k], gt.panels[v])
            n = len(p.panels[k].edges)
            if n != len(gt.panels[v].edges) or not rotation(edge, n):
                broken.append(k)
        return {
            "state": "correspondence",
            "level": level,
            "broken": broken,
            "mapping": perm,
        }
    if not a["full_rule"]:
        raise ValueError("Missing operation on exact cases")
    if a["t2"]:
        return {"state": "passed" if a["joint"] else "later"}
    if len(pred) != len(target) or not pred:
        raise ValueError("Incomplete request")
    tests = {
        k: radius(p, ops)
        for k, ops in zip(TASKS, (pred, target, [*pred, *target]), strict=True)
    }
    return {"state": "tolerance", "self_pass": a["self_pass"], "tests": tests}


def drawings(root):
    return [
        old.verify(root / study / "draw", receipt)
        for study, receipt in (
            (old.grade.STUDY, old.grade.DRAW),
            (old.study.STUDY, old.extra.DRAW),
            (audit.replay.study.STUDY, audit.replay.DRAW),
        )
    ]


def load(sources, i):
    first, more, current = [checked(*s, i) for s in sources]
    owner = more["owners"]["partners"]
    r = {**first["outputs"], **more["outputs"]}[owner]
    cases = {"coupled": r}
    m = current["owners"]["local"]
    if m != "rejected":
        cases["local"] = r if m == "coupled" else current["outputs"][m]
    return cases


def rows(root, paired, refs, ids):
    src = drawings(root)
    truth = cohort(paired, refs)
    for a in audit.validated(root, paired, refs):
        i = a["rank"]
        if i not in ids:
            continue
        cases = load(src, i)
        result = {}
        for m in ARMS:
            if a["discrete"][m]["common"]:
                result[m] = assess(cases[m], truth[i - 1], a["scores"][m])
            else:
                result[m] = {"state": "outside"}
        yield {
            "rank": i,
            "scores": result,
            "input": [s[1][f"case_{i:03d}.json"] for s in src],
        }


def tables(result):
    counts = []
    obstructions = []
    for m in ARMS:
        v = [r["scores"][m] for r in result]
        fail = [r for r in v if r["state"] == "correspondence"]
        residuals = [r for r in v if r["state"] == "tolerance"]
        counts.append(
            {
                "layout": m,
                "n": len(v),
                **{k: sum(r["state"] == k for r in v) for k in OUTCOMES},
                "panel": sum(r["level"] == 0 for r in fail),
                "role": sum(0 < r["level"] < 4 for r in fail),
                "edge": sum(r["level"] == 4 for r in fail),
                "broken": sum(bool(r["broken"]) and r["level"] == 4 for r in fail),
                "self_pass": sum(r["self_pass"] for r in residuals),
            }
        )
        for k in TASKS:
            tests = [r["tests"][k] for r in residuals]
            obstructions.append(
                {
                    "layout": m,
                    "method": k,
                    "n": len(tests),
                    **{c: sum(x["first"] == c for x in tests) for c in BLOCKS},
                    "clean": sum(
                        x["first"] == "feasible" and not x["cut"] for x in tests
                    ),
                    **{
                        kind: sum(x["blocked"].count(kind) for x in tests)
                        for kind in ("seam_equal", "ease", "gather")
                    },
                }
            )
    return {"contact_obstructions.csv": counts, "contact_radius.csv": obstructions}


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": audit.replay.protocol(paired, refs),
        "scores": audit.FULL,
        "helpers": signature(
            (
                "minimum_seam_radius",
                "free_boundary_lengths",
                "audit_ordered_instructions",
                "score_stitch_vertex",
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
