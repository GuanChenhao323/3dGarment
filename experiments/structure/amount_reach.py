"""Check corrected commands against an outer bound on endpoint and handle motion."""

import argparse
from pathlib import Path

import numpy as np
from free_boundary_lengths import optimize, restore
from predict_stitch_program import digest
from seam_fragments import signature
from seam_reach import floor_error
from solve_local_seam_graph import residual

from experiments.structure import amount_timing_oracle as trial
from experiments.structure import projection_barriers as bounds
from sewable.gen.stitch_program import expand

STUDY = "amount_reach"
SPEC = Path("docs/amount-reach.md")
store = trial.store
ARCHIVES = {
    trial.STUDY: "d242cd6c30c98ea3f327d2d38d6830c7d8637c2ad098c3271754bd98b87dfd86"
}


def radius(delta):
    uv = np.asarray(delta) @ np.array([[1, 1], [1, -1]])
    return float(np.ptp(uv, axis=0).max()) / 2


def shift(p, q):
    return round(
        1000
        * max(radius(q.panels[k].vertices - v.vertices) for k, v in p.panels.items())
    )


def evaluate(archive):
    if archive["kind"] == "excluded":
        return {"kind": "excluded"}
    draws = {}
    finals = {}
    for k in ("late", "early"):
        rec = archive[k]["projection"]
        score = archive[k]["scores"]["final"]
        if not score["valid"] or rec["rules"]["a"] != archive["commands"]:
            raise ValueError("Missing projection")
        obj = rec["drawing"]["geometry"]
        p = trial.pattern(rec["drawing"])
        q = restore(p, **rec["solutions"]["a"]["step"])
        ops = expand(obj, archive["commands"])
        if (
            sum(residual(q, o) > 3 for o in ops) != score["self_bad"]
            or round(trial.audit.displacement(p, q) * 1000) != score["peak_um"]
        ):
            raise ValueError("Different motion or seam residual")
        draws[k] = p
        finals[k] = q
    p = draws["late"]
    ops = expand(
        archive["late"]["projection"]["drawing"]["geometry"], archive["commands"]
    )
    if (
        round(1000 * trial.audit.displacement(p, draws["early"]))
        != archive["early"]["motion_um"]
    ):
        raise ValueError("Redrawing changed")
    sol = optimize(p, ops, turn=True, hard=True)
    outside = sol is None or sol["radius"] > 10.00001
    z = archive["late"]["scores"]["final"]
    if outside and z["self_pass"]:
        raise ValueError("Measured solution violates hard test")
    evidence = []
    for i, op in enumerate(ops):
        if residual(p, op) <= 3:
            continue
        lo = floor_error(op, *(bounds.relaxed(p.edge(tuple(ref))) for ref in op[1:3]))
        if lo > 3.000001:
            evidence.append([i, float(lo)])
    if evidence and not outside:
        raise ValueError("Unexpected relaxed exclusion")
    return {
        "kind": archive["kind"],
        "late": z["joint"],
        "early": archive["early"]["scores"]["final"]["joint"],
        "outside": int(outside),
        "radius": None if sol is None else sol["radius"],
        "relaxed": int(bool(evidence)),
        "evidence": evidence,
        "satisfied": z["self_pass"],
        "raw_um": shift(p, draws["early"]),
        "final_um": shift(p, finals["early"]),
    }


def tables(rows):
    valid = [r for r in rows if r["kind"] != "excluded"]
    subsets = {
        "all": valid,
        "gather": [r for r in valid if r["kind"] == "gather"],
        "ease": [r for r in valid if r["kind"] == "ease"],
        "late_pass": [r for r in valid if r["late"]],
        "late_miss": [r for r in valid if not r["late"]],
        "gain": [r for r in valid if r["early"] and not r["late"]],
        "neither": [r for r in valid if not r["early"] and not r["late"]],
        "loss": [r for r in valid if r["late"] and not r["early"]],
    }
    if len(valid) != 54 or len(subsets["gain"]) != 25:
        raise ValueError("S331 drift")
    out = []
    for k, part in subsets.items():
        out.append(
            {
                "subset": k,
                "n": len(part),
                **{
                    key: sum(r[key] for r in part)
                    for key in ("late", "early", "satisfied", "outside", "relaxed")
                },
                "excluded_seams": sum(len(r["evidence"]) for r in part),
                "raw_over": sum(r["raw_um"] > 10000 for r in part),
                "final_over": sum(r["final_um"] > 10000 for r in part),
                "max_final_um": max((r["final_um"] for r in part), default=0),
            }
        )
    return {"amount_reach_scores.csv": out}


def run(root, full, published):
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [digest(Path(m.__file__)) for m in (trial, bounds, store)],
        "helpers": signature(
            (
                "free_boundary_lengths",
                "seam_reach",
                "solve_local_seam_graph",
                "minimum_seam_radius",
                "shared_lengths",
                "score_coupled_images",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items[0]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for flag in ("full", "published"):
        p.add_argument("--" + flag, action="store_true")
    run(**vars(p.parse_args()))
