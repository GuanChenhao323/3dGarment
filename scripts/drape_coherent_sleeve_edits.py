"""Export a matched clean-reference, original and coherent sleeve edit for material relaxation."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from condition_gather_edit import dimension
from evaluate_contextual_seam_lengths import selected_rows
from export_repair_spec import native_edges
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from probe_budget_feasibility import probe_pattern
from probe_collapsed_seams import native_mesh
from propagate_mirrored_gather import propagate_sleeve_cap
from repair_with_contextual_amounts import bilateral, repair_from_peer_amount
from sewable.check import check_pattern
from sewable.solver import SolverConfig, accepted, solve
from sewable.solver.edit import prepare_edit


def prepare(a):
    trials = json.loads(a.trials.read_text())
    ids = {a.garment + ":geo2con"}
    rid = next(iter(ids))
    c, d, pr = (
        selected_rows(f, None, ids)[rid] for f in (a.clean, a.damaged, a.predictions)
    )
    gid = a.garment
    batch, body, sid = gid.split("__")
    archive = json.loads((a.trace / (sid + ".json")).read_text())
    if (
        archive["id"] != gid
        or not archive["pair"]
        or c["messages"][-1] != d["messages"][-1]
    ):
        raise ValueError("Unmatched registered edit case")
    k = pair(*archive["pair"])
    target = c["messages"][-1]["content"][0]["text"]
    truth = relations(target)[k][0]
    long, short = map(tuple, truth[1:3])
    clean, oracle = decode(target, c["geometry_text"])
    raw, _ = decode(target, d["geometry_text"])
    text = pr["text"]
    geo = json.loads(d["geometry_text"])
    gl = relations(text)
    _, graph = decode(text, d["geometry_text"])
    models, _ = load(a.weights)
    orig, _ = proposed(raw, geo, {}, models, "geometry", implicated_edges(geo, gl))
    fixed = repair_from_peer_amount(raw, geo, gl, models, orig, "quieter_peer")
    declared = gl[k][0]
    edge = tuple(map(tuple, declared[1:3]))
    factor = bilateral(geo, gl, models)["quieter_peer"][edge]
    updated, changes = propagate_sleeve_cap(fixed, graph, graph, edge, factor, True)
    if not changes:
        raise ValueError("Registered cap update is unavailable")
    native_file = a.dataset / batch / body / sid / (sid + "_specification.json")
    native = json.loads(native_file.read_text())
    replay, _ = native_edges(native, fixed)
    if (
        hashlib.sha256(json.dumps(replay).encode()).hexdigest()
        != archive["arms"]["quieter_peer"]["spec"]
    ):
        raise ValueError("Registered repair CAD changed")
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    ids_path = a.out / "ids.txt"
    if not ids_path.exists():
        ids_path.write_text(gid + "\n")
    if ids_path.read_text().splitlines() != [gid]:
        raise ValueError("Existing drape roster differs")
    record_json(
        a.out / "protocol.json",
        {
            "id": gid,
            "target": archive["pair"],
            "changes": changes,
            "config": hashlib.sha256(a.config.read_bytes()).hexdigest(),
            "selection": "previously recovered gather with failed common-graph edits",
            "solver_trials": hashlib.sha256(a.trials.read_bytes()).hexdigest(),
        },
    )
    summary = {}
    for method, pattern, eg in (
        ("reference", clean, oracle),
        ("original", fixed, graph),
        ("coupled", fixed, updated),
    ):
        for delta in (0, 5):
            request = raw.edge(short).length() + delta
            p, g, cfg, _ = prepare_edit(
                pattern,
                eg,
                dimension("observed_short_dimension", short, request),
                SolverConfig(max_move_mm=5, move_budget="fail"),
            )
            result = solve(p, g, cfg)
            ok = bool(accepted(result))
            q = result.pattern if ok else p
            move = max(result.moved_mm.values(), default=0)
            retry = None
            if result.reason == "moved_too_much":
                evidence, alternative = probe_pattern(p, g, oracle, cfg, result)
                retry = evidence["selected"]
                if alternative is not None:
                    ok = True
                    q = alternative
                    move = evidence[retry]["max_move_mm"]
            check = check_pattern(q, oracle).to_json()["summary"]
            valid = all(
                check[k]["status"] in ("pass", "warn") for k in ("T0", "T1", "T2")
            )
            x, y = q.edge(long).length(), q.edge(short).length()
            meets = abs(y - request) <= 0.1 and abs(x / truth[3] - y) <= 3
            if method != "reference":
                route = "base" if method == "original" else "mirrored_sleeve_cap"
                rec = next(
                    r
                    for r in trials
                    if r["id"] == gid
                    and r["method"] == "quieter_peer"
                    and r["route"] == route
                )
                entry = next(t for t in rec["trials"] if t["delta"] == delta)
                frozen = entry.get("budget_retry") or entry
                if (
                    ok != frozen["accepted"]
                    or valid != frozen["program_pass"]
                    or meets != frozen["meets"]
                    or abs(x - frozen["long_mm"]) > 1e-5
                    or abs(y - frozen["short_mm"]) > 1e-5
                ):
                    raise ValueError("Registered edit result differs")
            name = f"{method}_{delta}"
            folder = a.out / sid / name
            folder.mkdir(parents=True, exist_ok=True)
            spec, _ = native_edges(native, q)
            path = folder / native_file.name
            record_json(path, spec)
            mesh = native_mesh(path, resolution)
            row = {
                "id": gid,
                "arm": name,
                "edit_accepted": ok,
                "program_pass": valid,
                "meets": meets,
                "requested_short_mm": request,
                "short_mm": y,
                "long_mm": x,
                "max_move_mm": move,
                "budget_mm": cfg.max_move_mm,
                "retry": retry,
                "mesh": mesh,
            }
            record_json(folder / "export.json", row)
            summary[name] = row
    record_json(a.out / "preflight.json", summary)


def score(a):
    from compare_drape_surfaces import directed as surface_distance, read_surface
    from native_stitch_indices import load_indexed_native
    from trace_draped_seams import directed, get_curves

    proto = json.loads((a.out / "protocol.json").read_text())
    gid = proto["id"]
    batch, body, sid = gid.split("__")
    key = pair(*proto["target"])
    _, indices = load_indexed_native(
        a.dataset / batch / body / sid / (sid + "_specification.json")
    )
    (stitch,) = [i for i, s in indices.items() if pair(s.a, s.b) == key]
    results = {}
    base = a.out / "simulations"
    for delta in (0, 5):
        ref = None
        reference_surface = None
        for method in ("reference", "original", "coupled"):
            name = f"{method}_{delta}"
            r = json.loads((base / sid / name / "result.json").read_text())
            if r["protocol"]["id"] != gid or r["protocol"]["arm"] != name:
                raise ValueError("Unmatched simulation arm")
            out = {
                "failure": r.get("failure"),
                "edit_accepted": r["export"]["edit_accepted"],
                "program_pass": r["export"]["program_pass"],
            }
            if r.get("drape"):
                drape = r["drape"]
                out.update(
                    {
                        k: drape[k]
                        for k in ("static", "self_collisions", "body_collisions")
                    }
                )
                curve = get_curves(base, sid, name).get(stitch)
                surface = read_surface(Path(drape["final_mesh"]), 10)
                if method == "reference":
                    ref = curve
                    reference_surface = surface
                elif reference_surface is not None:
                    x, y = surface_distance(
                        surface, reference_surface, 20000, 0
                    ), surface_distance(reference_surface, surface, 20000, 1)
                    out["surface_mm"] = (x["mean_mm"] + y["mean_mm"]) / 2
                    if ref is not None and curve is not None:
                        x, y = directed(curve, ref), directed(ref, curve)
                        out["target_position_mm"] = (x["mean_mm"] + y["mean_mm"]) / 2
                        out["target_arc_error_mm"] = abs(
                            x["source_arclength_mm"] - y["source_arclength_mm"]
                        )
            results[name] = out
    record_json(
        a.out / "metrics.json", {"id": gid, "target": proto["target"], "arms": results}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("prepare")
    e.add_argument("--garment", required=True)
    for k in (
        "clean",
        "damaged",
        "predictions",
        "trials",
        "trace",
        "weights",
        "config",
        "out",
        "dataset",
    ):
        e.add_argument("--" + k, type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--dataset", type=Path, required=True)
    a = p.parse_args()
    (prepare if a.action == "prepare" else score)(a)
