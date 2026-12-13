"""Audit the matched-declaration residual failures of the contact-order beam."""

import argparse
import json
from pathlib import Path

from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from grade_contact_tables import reason
from grade_port_stream import RULES, evaluate
from guard_cut_geometry import failures
from minimum_seam_radius import isolated
from predict_stitch_program import digest, read, record_json
from run_free_boundary import attempt
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact


def replay(row, drawing, ref):
    p = parse_output(compact(drawing["geometry"]), "geometry")[0]
    ops = row["declared"]
    solution = optimize(p, ops, hard=True)
    if solution is None or abs(solution["radius"] - row["minimum_mm"]) > 1e-6:
        raise ValueError("Minimum changed")
    chord, individual = isolated(p, ops)
    if row["radius"] == "outside":
        if solution["radius"] <= 10.00001:
            raise ValueError("Wrong bound")
        return {
            "block": "chord" if chord else "edge" if individual else "joint",
            "chord": chord,
            "individual": individual,
        }
    if individual or solution["radius"] > 10.00001:
        raise ValueError("Unexpected relaxed limit")
    # Zero interior targeting is the archived diagnostic. Use the existing 2.99 mm target on every seam.
    ev = attempt(p, ops, True, False)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    exact = int(contour_key(*structure(drawing["geometry"])) == target)
    scores, tr = evaluate(
        ref,
        target,
        reference(ref),
        {"drawing": drawing, "solutions": dict.fromkeys(RULES, ev)},
        exact,
    )
    if json.loads(compact(tr["initial"]["ops"])) != ops:
        raise ValueError("Incomplete or changed mapping")
    q = restore(p, solution)
    return {
        "block": "inside",
        "margin": ev,
        "scores": scores["equal"],
        "proof": tr["equal"],
        "hard_max": max(residual(q, op) for op in ops),
        "hard_cut": int(bool(failures(q))),
    }


def run(paired, refs, draw, prior, out, first):
    source = read(prior / "all/done.json")
    archive = read(draw / "all/done.json")
    meta = read(prior / "protocol.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and source["source"] == digest(prior / "protocol.json")
        and archive["source"] == digest(draw / "protocol.json")
        and meta["archives"][0] == digest(draw / "all/done.json")
        and read(draw / "protocol.json")["paired"] == digest(paired / "paired.json")
        and meta["helpers"] == signature(meta["helpers"])
    ):
        raise ValueError("Different archive")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(prior / "all/done.json"),
            "code": digest(Path(__file__)),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "grade_contact_tables",
                    "grade_port_stream",
                    "free_boundary_lengths",
                    "minimum_seam_radius",
                    "run_free_boundary",
                    "seam_reach",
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
    records = []
    for i in range(1, 1 + (8 if first else SIZE)):
        name = f"case_{i:03d}.json"
        r = checked(prior, source["files"], i)
        if (
            r["design"] != cases[i - 1]["design_id"]
            or r["inputs"][0] != archive["files"][name]
        ):
            raise ValueError("Changed design")
        if r["radius"] == "na":
            continue
        if reason(r["scores"]["declared"]) != "residual":
            raise ValueError("Wrong stratum")
        if not first and i <= 8:
            v = checked(out, pilot["files"], i)
        else:
            d = checked(draw, archive["files"], i)["entries"]["beam"]["drafts"]["free"]
            v = {
                "source": stamp,
                "rank": i,
                "input": source["files"][name],
                **replay(r, d, cases[i - 1]),
            }
            record_json(out / name, json.loads(compact(v)))
        records.append(v)
        files[name] = digest(out / name)
    table = []
    for k in ("inside", "chord", "edge", "joint"):
        subset = [v for v in records if v["block"] == k]
        table.append(
            {
                "support": k,
                "n": len(subset),
                "hard_cut": sum(v.get("hard_cut", 0) for v in subset),
                "hard_within_eps": sum(
                    v.get("hard_max", 4) <= 3.000001 for v in subset
                ),
                "margin_tried": sum("scores" in v for v in subset),
                "margin_verified": sum(
                    v.get("scores", {}).get("verified", 0) for v in subset
                ),
                "margin_over": sum(v.get("scores", {}).get("over", 0) for v in subset),
                "margin_failed": sum(
                    "scores" in v and not v["scores"]["valid"] for v in subset
                ),
            }
        )
    finish(out, "first" if first else "all", files, {"limits.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
