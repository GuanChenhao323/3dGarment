"""CPU replay of unedited and edited generated drawings with identical physical parameters."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_alterations import SOURCES, prepare
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from diagnose_assembly_stages import intersections
from direct_gather_mode import finish
from draw_port_stream import checked
from export_alterations import extra, recover
from predict_stitch_program import digest, read, record_json
from score_rule_recovery import materialize
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import check_mesh, mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import (
    XPBDConfig,
    build_constraints,
    seam_alignment,
    simulate,
)


def segment_strain(rest, xyz, pairs):
    """Both sides of the stitched boundary, before any distance averaging."""
    seg = np.linalg.norm(np.diff(rest[pairs], axis=0), axis=-1)
    if not seg.size or np.any(seg <= 0):
        raise ValueError("Invalid boundary segment")
    deformed = np.linalg.norm(np.diff(xyz[pairs], axis=0), axis=-1)
    return float(np.percentile(np.abs(deformed / seg - 1), 95))


def snapshot(x, mesh, body, node):
    if not np.isfinite(x).all():
        raise ArithmeticError("Nonfinite state")
    means, maxima = seam_alignment(x, mesh)
    distance = body.sdf(x)
    hits = intersections(x, mesh, node)
    return {
        "gap_mean": means,
        "gap_max": maxima,
        "strain": [segment_strain(mesh.rest_2d, x, pairs) for pairs in mesh.seam_pairs],
        "inside": int((distance < 0).sum()),
        "min_distance": float(np.min(distance)),
        "top": float(x[:, 1].max()),
        "nonlocal_pairs": int(hits[1]),
    }


def drape(p, body, cfg, path):
    mesh = mesh_pattern(p, 25.0, use_triangle=True)
    if check_mesh(mesh, p):
        raise ValueError("Invalid triangulation")
    mesh.x = place_metadata(mesh, p)
    x0 = mesh.x.copy()
    node = build_constraints(mesh, cfg).node
    saved = {}

    def capture(i, x, _):
        if i == 39:
            saved["closed"] = x.copy()
        return False

    result = simulate(mesh, body, cfg, callback=capture)
    if result.frames_simulated != 240 or result.meta["stopped_by"] != "frame_cap":
        raise RuntimeError("Stopped by " + result.meta["stopped_by"])
    states = {"start": x0, **saved, "final": result.final}
    if len(states) != 3:
        raise RuntimeError("Missing closure frame")
    measures = {k: snapshot(x, mesh, body, node) for k, x in states.items()}
    np.savez_compressed(
        path,
        **states,
        faces=mesh.faces,
        rest=mesh.rest_2d,
        node=node,
        pairs=np.vstack(mesh.seam_pairs),
        offsets=np.cumsum([0] + list(map(len, mesh.seam_pairs))),
    )
    return {
        "frames": int(result.frames_simulated),
        "static": int(result.converged),
        "vertices": mesh.n_vertices,
        "seconds": round(result.runtime_s, 3),
        "states": measures,
        "mesh": digest(path),
    }


def replay_arm(p, body, cfg, out, stem, stamp, files):
    name = stem + ".json"
    dest = out / name
    path = out / (stem + ".npz")
    if not dest.exists():
        try:
            res = drape(p, body, cfg, path)
        except (ArithmeticError, ValueError, RuntimeError) as e:
            res = {"error": type(e).__name__, "reason": str(e)}
        record_json(dest, {"source": stamp, "arm": stem, "result": res})
    record = read(dest)
    if record["source"] != stamp or record["arm"] != stem:
        raise ValueError("Changed arm")
    res = record["result"]
    if "mesh" in res:
        if res["mesh"] != digest(path):
            raise ValueError("Changed drape")
        files[path.name] = res["mesh"]
    files[name] = digest(dest)
    print(
        stem,
        res.get("frames", 0),
        res.get("seconds", 0),
        res.get("reason", ""),
        flush=True,
    )
    return name


def cases(data, exported):
    selected = [r for r in data["requests"] if extra(r)]
    for r, z in zip(selected, exported["exports"], strict=True):
        if any(z[k] != r[k] for k in ("stitch", "side", "feasible", "path")):
            raise ValueError("Different export")
        for stage in ("metric", "mesh25", "mesh10"):
            v = z["values"][stage]
            if "failure" in v or v["issues"] or bool(v["over"]) == bool(r["feasible"]):
                raise ValueError("Boundary audit changed")
    return selected


def run(roots, base, dual, exported, out, first):
    bm, bh = inputs(base, "all", "audit_alterations")
    dm, dh = inputs(dual, "all", "replay_alterations")
    em, eh = inputs(exported, "all", "export_alterations")
    locks = [inputs(d, "all", s)[1] for d, s in zip(roots, SOURCES, strict=True)]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or em["source"] != digest(dual / "all/done.json")
        or dm["source"] != digest(base / "all/done.json")
        or bm["inputs"] != [digest(d / "all/done.json") for d in roots]
    ):
        raise ValueError("Unpaired simulations")
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    if cfg.closed_seams or cfg.zero_gravity_frames != 40:
        raise ValueError("Changed schedule")
    body = procedural_body()
    out.mkdir(parents=True, exist_ok=True)
    modules = {
        k: digest(Path("sewable/pipeline") / (k + ".py"))
        for k in ("xpbd", "xpbd_warp", "body", "place", "mesh")
    }
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **em["helpers"],
            **signature(("export_alterations", "diagnose_assembly_stages")),
        },
        "modules": modules,
        "source": digest(exported / "all/done.json"),
        "avatar": "procedural_body",
        "spacing": 25,
        "config": cfg.to_dict(),
    }
    record_json(out / "protocol.json", json.loads(compact(meta)))
    stamp = digest(out / "protocol.json")
    files = {}
    pilot = {} if first else inputs(out, "first", "drape_alterations")[1]
    n = edits = ok = 0
    for i in range(1, 501):
        f = f"case_{i:03d}.json"
        if f not in eh:
            continue
        e = checked(exported, eh, i)
        d = checked(dual, dh, i)
        if (
            e["input"] != dh[f]
            or d["input"] != bh[f]
            or checked(base, bh, i)["input"] != [h[f] for h in locks]
        ):
            raise ValueError("Different input")
        selected = cases(d, e)
        records = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        entries, _ = materialize(*records[:7])
        _, p, rules = prepare(entries["separate"], *records[7:])
        slots = {pair(s.a, s.b): j for j, s in enumerate(p.stitches)}
        if len(slots) != len(p.stitches):
            raise ValueError("Duplicate stitches")
        baseline = replay_arm(p, body, cfg, out, f"{i:03d}_base", stamp, files)
        events = []
        for j, r in enumerate(selected):
            idx = r["stitch"]
            slot = slots[pair(*rules["original"][idx][1:3])]
            q = recover(p, rules, r)
            if any(q.panels[k].placement != v.placement for k, v in p.panels.items()):
                raise ValueError("Changed placement")
            arm = replay_arm(q, body, cfg, out, f"{i:03d}_edit{j:02d}", stamp, files)
            events.append(
                {
                    "result": arm,
                    "slot": slot,
                    "stitch": idx,
                    "side": r["side"],
                    "gap2d": r["gap"],
                    "feasible": r["feasible"],
                    "support": r["accept"]["support_program"],
                }
            )
        record_json(
            out / f,
            {
                "source": stamp,
                "rank": i,
                "input": eh[f],
                "base": baseline,
                "events": events,
            },
        )
        files[f] = digest(out / f)
        n += 1
        edits += len(events)
        ok += sum(r["feasible"] for r in events)
        if n == 1:
            if first:
                break
            if files != pilot:
                raise ValueError("Pilot mismatch")
    if not first and (n, edits, ok) != (53, 135, 101):
        raise ValueError("Missing edits")
    print("designs", n, "edits", edits, "feasible", ok, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs=len(SOURCES))
    for k in ("base", "dual", "exported", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
