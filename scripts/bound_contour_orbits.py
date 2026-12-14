"""Minimum shared displacement to meet the union of equivalent reference assignments."""

import argparse
import json
from pathlib import Path

from audit_contour_orbits import ARMS, programs
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from guard_cut_geometry import failures
from intervene_contact_amount import pattern
from minimum_seam_radius import isolated
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import structure


def limits(p, ops):
    relaxed, single = isolated(p, ops)
    solution = optimize(p, ops, hard=True)
    within = int(solution is not None and solution["radius"] <= 10.00001)
    cut = 0
    if within:
        q = restore(p, solution)
        if single or max(residual(q, op) for op in ops) > 3.00001:
            raise ValueError("Inconsistent bounds")
        cut = int(not failures(q))
    return {
        "within": within,
        "clean_witness": cut,
        "rotation_block": int(bool(relaxed)),
        "single_block": int(bool(single)),
        "joint_only": int(not within and not single),
        "infeasible": int(solution is None),
        "radius": None if solution is None else solution["radius"],
        "single": single,
        "relaxed": relaxed,
    }


def assess(d, row, ref):
    e = d["entry"]
    src = structure(e["drafts"][e["owners"]["learned"]]["geometry"])
    gt = structure(json.loads(ref["geometry_text"]))
    _, truth = reference(ref)
    _, _, _, sets = programs(src, gt, truth)
    if sum(len(z) > 1 for z in sets.values()) != row["ambiguous"]:
        raise ValueError("Rule drift")
    ops = sorted(t for z in sets.values() for t in z)
    result = {}
    for m in ARMS:
        owner = e["owners"][m]
        result[m] = limits(pattern(e["drafts"][owner]), ops)
        if row["scores"][m]["directed"] > result[m]["within"]:
            raise ValueError("Blind solution outside bound")
    return {"values": result, "ops": ops}


def tables(rows):
    exact = [r for r in rows if r["signed"]]
    other = [r for r in exact if r["gathers"] == "other"]
    groups = {
        "exact": exact,
        "other": other,
        "other_unique": [r for r in other if not r["ambiguous"]],
        "other_ambiguous": [r for r in other if r["ambiguous"]],
        "other_complete": [r for r in other if r["complete"]],
        "other_incomplete": [r for r in other if not r["complete"]],
    }
    stats = []
    for tag, seq in groups.items():
        if not seq:
            continue
        for arm in ARMS:
            v = [r["values"][arm] for r in seq]
            stats.append(
                dict(
                    support=tag,
                    n=len(seq),
                    method=arm,
                    **{
                        k: sum(s[k] for s in v)
                        for k in (
                            "within",
                            "clean_witness",
                            "rotation_block",
                            "single_block",
                            "joint_only",
                            "infeasible",
                        )
                    },
                    **{
                        k + "_" + m: sum(
                            (r["values"][arm]["within"] - r["values"][m]["within"]) == d
                            for r in seq
                        )
                        for m in ARMS
                        for k, d in (("gain", 1), ("loss", -1))
                    },
                )
            )
    return {"bounds.csv": stats}


def run(paired, refs, draw, graded, audit, out, first):
    roots = (draw, graded, audit)
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Changed archive")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["refs"] != digest(refs)
        or meta[2]["sources"] != hashes[:2]
        or meta[2]["code"]
        != digest(Path(__file__).with_name("audit_contour_orbits.py"))
    ):
        raise ValueError("Different cohort")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "sources": hashes,
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_contour_orbits",
                    "minimum_seam_radius",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                    "shared_lengths",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    files = {}
    rows = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        r = checked(audit, src[2]["files"], i)
        if (
            r["inputs"] != [s["files"][name] for s in src[:2]]
            or r["design"] != cases[i - 1]["design_id"]
        ):
            raise ValueError("Wrong design")
        if not first and i <= SIZE + 8:
            row = checked(out, pilot["files"], i)
        else:
            row = {
                "rank": i,
                "design": r["design"],
                "source": stamp,
                "signed": r["signed"],
                "input": src[2]["files"][name],
            }
            if row["signed"]:
                row.update({k: r[k] for k in ("gathers", "ambiguous", "complete")})
                row.update(assess(checked(draw, src[0]["files"], i), r, cases[i - 1]))
            record_json(out / name, row)
        if row["input"] != src[2]["files"][name]:
            raise ValueError("Pilot drift")
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "audit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
