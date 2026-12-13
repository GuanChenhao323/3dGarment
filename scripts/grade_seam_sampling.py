"""Apply predicted tolerances to seam discretization and audit true triangulated boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_boundary_lengths import errors, failed, length
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.pipeline.mesh import check_mesh, mesh_pattern
from sewable.pipeline.seam_sampling import mesh_with_counts, plans

METHODS = ("standard", "curvature", "program")
FIELDS = (
    "valid",
    "matched",
    "prev",
    "bad",
    "new",
    "fixed",
    "own_prev",
    "own_bad",
    "own_new",
    "design_new",
    "verified",
    "retained",
    "segments",
    "added",
    "changed",
    "vertices",
    "triangles",
    "skinny",
    "issues",
    "failed",
    "angle_mdeg",
)


def read_lengths(mesh):
    return {k: length(mesh.rest_2d[ids]) for k, ids in mesh.edge_vertices.items()}


def audit(q, ops, truth, verified, replay):
    schemes = plans(q, ops)
    base = schemes["standard"]
    exact = {k: q.edge(k).length() for k in base}
    prev = failed(errors(exact, truth))
    own = failed(errors(exact, ops))
    if verified and prev:
        raise ValueError("Verified layout with a reference error")
    cache = {}
    scores = {}
    proof = {}
    for m in METHODS:
        counts = schemes[m]
        key = tuple(sorted(counts.items()))
        if key in cache:
            scores[m] = scores[cache[key]]
            proof[m] = {"owner": cache[key]}
            continue
        cache[key] = m
        z = dict.fromkeys(FIELDS, 0)
        z.update(
            valid=1,
            matched=len(truth),
            prev=len(prev),
            own_prev=len(own),
            verified=verified,
            segments=sum(counts.values()),
            added=sum(counts.values()) - sum(base.values()),
            changed=int(counts != base),
        )
        info = {"increases": [[k, n - base[k]] for k, n in key if n != base[k]]}
        try:
            mesh = (
                mesh_pattern(q, 25.0, True)
                if m == "standard"
                else mesh_with_counts(q, counts, 25.0, True)
            )
            if replay and m == "standard":
                test = mesh_with_counts(q, counts, 25.0, True)
                for field in ("rest_2d", "faces", "vertex_panel", "face_panel"):
                    np.testing.assert_array_equal(
                        getattr(mesh, field), getattr(test, field)
                    )
                for a, b in zip(mesh.seam_pairs, test.seam_pairs, strict=True):
                    np.testing.assert_array_equal(a, b)
            issues = check_mesh(mesh, q)
            measured = read_lengths(mesh)
            if any(len(mesh.edge_vertices[k]) != n + 1 for k, n in counts.items()):
                raise AssertionError("Unexpected boundary")
            bad = failed(errors(measured, truth))
            pred = failed(errors(measured, ops))
            z.update(
                bad=len(bad),
                new=len(bad - prev),
                fixed=len(prev - bad),
                own_bad=len(pred),
                own_new=len(pred - own),
                design_new=int(bool(bad - prev)),
                retained=int(verified and not bad and not issues),
                vertices=mesh.n_vertices,
                triangles=len(mesh.faces),
                issues=int(bool(issues)),
                skinny=int(mesh.quality["min_angle_deg"] < 5),
                angle_mdeg=round(1000 * mesh.quality["min_angle_deg"]),
            )
            info.update(
                bad=sorted(bad),
                new=sorted(bad - prev),
                own_new=sorted(pred - own),
                issues=issues,
            )
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            z["failed"] = 1
            info["failure"] = str(exc)
        scores[m] = z
        proof[m] = info
    if scores["program"]["segments"] != scores["curvature"]["segments"]:
        raise ValueError("Different boundary budget")
    return scores, proof


def run(vec, base, common, grade, out, first):
    roots = (vec, base, common, grade)
    names = (
        "draw_panel_vectors",
        "grade_panel_vectors",
        "project_common_start",
        "grade_common_start",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if not out.resolve().is_relative_to(Path.home().resolve()) or [
        meta[-1]["inputs"][i] for i in (0, 3, 2)
    ] != [digest(p / "protocol.json") for p in roots[:3]]:
        raise ValueError("Mixed archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[-1]["helpers"],
                **signature((*names, "audit_boundary_lengths")),
            },
            "modules": {
                k: digest(Path("sewable") / (k + ".py"))
                for k in ("pipeline/mesh", "pipeline/seam_sampling", "check/seamline")
            },
            "inputs": hashes,
            "spacing": 25,
            "factor": 4,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        v, b, c, g = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if [g["input"][j] for j in (0, 3, 2)] != hh[:3]:
            raise ValueError("Different cases")
        d = v["drafts"]["free"]["drawing"]
        old = g["scores"]["separate"]
        if d["status"] == "ok":
            e = c["entries"][c["owners"]["separate"]]
            q = restore(
                parse_output(compact(d["geometry"]), "geometry")[0],
                **e["solution"]["step"],
            )
            scores, proof = audit(
                q,
                e["ops"],
                b["proof"]["free"]["initial"]["ops"],
                old["verified"],
                i <= 8,
            )
            if scores["standard"]["prev"] != old["over"]:
                raise ValueError("Changed original residual")
        else:
            if not old["generation_rejected"]:
                raise ValueError("Different rejection")
            scores = {m: dict.fromkeys(FIELDS, 0) for m in METHODS}
            proof = {}
        row = {
            "rank": i,
            "input": hh,
            "source": stamp,
            "scores": scores,
            **{k: g[k] for k in ("unseen", "novel", "population")},
        }
        record_json(out / f, json.loads(compact({**row, "proof": proof})))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in METHODS:
            seq = [r["scores"][m] for r in group]
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{k: sum(x[k] for x in seq) for k in FIELDS},
                }
            )
    finish(out, "first" if first else "all", files, {"sampling.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("vec", "base", "common", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
