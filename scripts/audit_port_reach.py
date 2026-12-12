"""Privileged reachability test on factored plans with the right ordered seams and free runs."""

import argparse
import json
from pathlib import Path

from audit_incomplete_structure import diagnose
from audit_stitch_novelty import records
from draw_port_stream import archive, checked, code
from free_boundary_lengths import restore
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def measure(target, d, ev, exact):
    obj = d["geometry"]
    a, b = structure(obj), structure(target)
    if (
        d["status"] != "ok"
        or contour_key(*a, True) != contour_key(*b, True)
        or (contour_key(*a) == contour_key(*b)) != bool(exact)
    ):
        raise ValueError("Different structural match")
    p = parse_output(compact(obj), "geometry")[0]
    arms = {"raw": (p,)}
    for label, k in (("equal_count", "equal"), ("median_count", "program")):
        if ev[k]["status"] != "ok":
            raise ValueError("Missing projected drawing")
        arms[label] = (restore(p, **ev[k]["step"]),)
    z, proof = diagnose(target, obj, "exact" if exact else "free", arms)
    z = {
        k.replace("equal_count", "equal").replace("median_count", "program"): v
        for k, v in z.items()
    }
    if z["blocked"] + z["coupled"] + z["feasible"] != 1 or z["addressed"] != len(
        p.stitches
    ):
        raise ValueError("Incomplete reachability calculation")
    return z, proof


def eligible(rows, first):
    aligned = [r for r in rows if r["ports"]["collapsed"]]
    if not first:
        return aligned
    # Exercise both matching modes and the one unseen exact example before scaling up.
    pilot = aligned[:8]
    for r in aligned:
        if r["unseen"] and r["ports"]["exact"] and r not in pilot:
            pilot.append(r)
    return pilot


def summary(rows):
    table = []
    for tag in ("total", "seen", "unseen"):
        g = [r for r in rows if tag == "total" or r["unseen"] == int(tag == "unseen")]
        for kind in ("all", "exact", "free"):
            q = [r for r in g if kind == "all" or r["exact"] == int(kind == "exact")]
            if q:
                table.append(
                    {
                        "support": tag,
                        "kind": kind,
                        "n": len(q),
                        **{k: sum(r["stats"][k] for r in q) for k in q[0]["stats"]},
                    }
                )
    return table


def run(paired, draw, topology, old, solved, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    path = paired / "program.val.jsonl"
    cfg = read(draw / "protocol.json")
    files = sealed(draw, "all")
    top = read(topology / "protocol.json")
    seal = read(topology / "done.json")
    base, df = archive(old, "predict_stitch_vertex")
    prior, sf = archive(solved, "solve_stitch_vertex")
    if (
        cfg["helpers"] != code()
        or cfg["code"] != digest(Path(__file__).with_name("draw_port_stream.py"))
        or cfg["input"] != top["input"]
        or cfg["paired"] != digest(paired / "paired.json")
        or digest(path) != read(paired / "paired.json")["val"]["program"]["sha256"]
        or seal["source"] != digest(topology / "protocol.json")
        or seal["files"]["cases.json"] != digest(topology / "cases.json")
        or base["paired"] != cfg["paired"]
        or prior["input"] != digest(old / "protocol.json")
        or cfg["solve"] != digest(solved / "all/done.json")
        or cfg["vertex"] != digest(old / "all/done.json")
    ):
        raise ValueError("Stale sources")
    cases = list(records(path))
    structures = read(topology / "cases.json")
    if not len(cases) == len(structures) == len(files) == 500 or [
        r["rank"] for r in structures
    ] != list(range(1, 501)):
        raise ValueError("Missing inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "draw": digest(draw / "all/done.json"),
            "topology": digest(topology / "done.json"),
            "refs": digest(path),
            "helpers": signature(
                (
                    "audit_incomplete_structure",
                    "audit_joint_alignment",
                    "audit_free_runs",
                    "minimum_seam_radius",
                    "probe_free_boundary",
                    "free_boundary_lengths",
                    "stitch_topology",
                    "draw_port_stream",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    proofs = {}
    for t in eligible(structures, first):
        i = t["rank"]
        name = f"case_{i:03d}.json"
        record = checked(draw, files, i)
        f = out / name
        if not f.exists():
            m = record["owner"]["ports"]
            if m == "prefix":
                d = checked(old, df, i)["paired"]
                ev = checked(solved, sf, i)["paths"]["paired"]
            else:
                d = record["rows"][m]["drawing"]
                ev = record["rows"][m]["solutions"]
            exact = t["ports"]["exact"]
            z, proof = measure(json.loads(target_of(cases[i - 1])), d, ev, exact)
            row = {
                "rank": i,
                "source": stamp,
                "unseen": t["unseen"],
                "exact": exact,
                "stats": z,
                "proof": proof,
            }
            record_json(f, json.loads(compact(row)))
        r = read(f)
        if r["source"] != stamp or r["rank"] != i or r["exact"] != t["ports"]["exact"]:
            raise ValueError("Wrong row")
        del r["proof"]
        rows.append(r)
        proofs[name] = digest(f)
        if len(rows) % 25 == 0:
            print(len(rows), flush=True)
    part = "first" if first else "all"
    write(out / (part + ".csv"), summary(rows))
    record_json(
        out / (part + ".json"),
        {"source": stamp, "files": proofs, "summary": digest(out / (part + ".csv"))},
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "draw", "topology", "old", "solved", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
