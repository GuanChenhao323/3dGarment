"""Resolve keep versus equalize from registered cloth points and emit the repaired and edited paper patterns."""

import argparse
import fcntl
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import yaml
from anchor_cap_repairs import anchored, select_span_candidate
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import decode, read
from export_repair_spec import NonrepresentableBezier, native_edges
from fit_sleeve_length_interval import choose_equalization_order, fit_length_interval
from fit_whole_sleeve_opening import choose_segment_order, plain_reference_interval, segment_fraction_error, whole_openings
from localize_sleeve_damage import digest
from probe_program_cap_ambiguity import canonical
from project_cap_neighbors import project_neighbors
from retrieve_cap_repair_from_drape import candidates
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites, changed_stitches
from sewable.core.pattern import load_garmentcode
from test_visible_cap_scan import distances
from test_cap_placement_recovery import propose
from transfer_sleeve_witnesses import cap_edges


def save(path, value):
    """Publish a finished JSON file atomically; existing experiment inputs are immutable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            try:
                os.link(temp, path)
            except FileExistsError:
                if read(path) != value:
                    raise ValueError(f"Output already contains a different experiment: {path}")
        finally:
            temp.unlink(missing_ok=True)


class CandidateSimulationFailure(RuntimeError):
    """The native solver could not produce this action surface."""


def candidate_mesh(a, action, spec, cache):
    if cache is None:
        protocol = {"spec_sha256": digest(spec), "config_sha256": digest(a.config),
                    "texture_sha256": digest(a.texture), "system": str(a.system_dir.resolve())}
        dest = spec.parent / "simulation"
        save(dest / "input.json", protocol)
        cache = dest / "result.json"
        if not cache.exists():
            r = compute(spec, None, dest, a)
            if r.get("failure"):
                raise CandidateSimulationFailure(f"{action} simulation failed: {r['failure']}. See {dest / 'solver.log'}")
            save(cache, {"protocol": protocol, **r})
    r = read(cache)
    if r.get("failure") or r["protocol"]["spec_sha256"] != digest(spec):
        raise ValueError(f"The {action} simulation does not match this action pattern")
    return r, cache


def emit_edits(source, raw, caps, arm, keep, factor):
    def place(lengths):
        variants = [anchored(raw, caps, True, True, span=s, target_lengths=lengths)
                    for s in ((arm, True, True), (None, False), None)]
        return project_neighbors(raw, select_span_candidate(raw, caps, variants), caps)

    repaired = raw if keep else place(None)
    lengths = {s: factor * raw.edge(s if keep else t).length() for s,t in caps}
    edited = repaired if factor == 1 else place(lengths)
    return native_edges(source, repaired)[0], native_edges(source, edited)[0]


def cad_outputs(source, arm, keep, factor, precision):
    native = load_garmentcode(source)
    raw = native if precision == "native" else decode(native)[0]
    caps = list(cap_edges(canonical(native)).values())
    repaired, edited = emit_edits(source, raw, caps, arm, keep, factor)
    if precision == "native" and keep:
        repaired = source
        if factor == 1:
            edited = source
    return repaired, edited


def gather_candidates(source, arm, precision, staged=False, inverse_rule="guides"):
    native = load_garmentcode(source)
    raw = native if precision == "native" else decode(native)[0]
    caps = list(cap_edges(canonical(raw)).values())
    if len(caps) != 4:
        raise ValueError("Expanded-sleeve inference requires four sleeve interfaces")
    hypotheses, info, choices = propose(raw, distal_branch=True, cubic_guides=True)
    kept = source if precision == "native" else native_edges(source, raw)[0]
    equalized, _ = emit_edits(source, raw, caps, arm, False, 1.)
    baseline = choices["cubic_guides"]
    if inverse_rule not in ("guides", "seams", "fractions"):
        raise ValueError("Unknown sleeve inverse rule")
    order = [baseline]
    if inverse_rule != "guides":
        limit = max(1e-6, info[baseline]["replay_mm"] + 1e-8)
        scores = {}
        for index, cut in hypotheses.items():
            if info[index]["replay_mm"] <= limit:
                value = info[index]["seams"] if inverse_rule == "seams" else segment_fraction_error(cut, caps)
                if value is not None:
                    scores[index] = round(value, 8)
        order = sorted(scores, key=lambda index: (scores[index], index != baseline, index)) + [baseline]
    for position, index in enumerate(order):
        try:
            reduced = native_edges(source, hypotheses[index])[0]
            break
        except NonrepresentableBezier:
            if position == len(order) - 1:
                raise
    result = {"keep":kept, "repair":equalized, "reduce":reduced}
    if staged:
        result["staged"] = cad_outputs(reduced,arm,False,1.,"native")[0]
    return result


def construction_outputs(specs, choice, arm, factor, preserve_admissible=False, whole_opening=None, segment_order=False,
                         plain_reach_mm=None, surface_order=False):
    """Use the draped choice for intent and the intermediate gather to place an uncuffed sleeve."""
    prior = {"direct": load_garmentcode(specs["keep"]), "staged": load_garmentcode(specs["reduce"])}
    caps = list(cap_edges(canonical(prior["direct"])).values())
    scores = {}
    fractions = {}
    if choice in ("repair", "staged"):
        ranked,preserved,scores = choose_equalization_order(prior,caps,arm)
        order = preserved if preserve_admissible else ranked
        if segment_order:
            order,fractions = choose_segment_order(prior,caps,ranked)
        if surface_order:
            order = "direct" if choice == "repair" else "staged"
        action = "repair" if order=="direct" else "staged"
        base = prior[order]
    else:
        action = choice
        base = prior["direct" if action=="keep" else "staged"]
    repaired = specs[action]
    repair_bounds = {}
    opening_details = {}
    length_evidence = None
    apply_dimension = choice in ("repair", "staged") and plain_reach_mm is not None
    if apply_dimension:
        length_evidence = plain_reference_interval(base, caps, arm, plain_reach_mm)
    if choice in ("repair", "staged"):
        cut,repair_bounds = fit_length_interval(base,load_garmentcode(repaired),caps,arm)
        if repair_bounds:
            repaired = native_edges(repaired,cut)[0]
        if whole_opening:
            cut,opening_details["repair"] = whole_openings(base,cut,caps,arm,keep_floor=whole_opening=="floor",
                                                           length_evidence=length_evidence,program_bounds=apply_dimension)
            repaired = native_edges(repaired,cut)[0]
    edit_bounds = repair_bounds
    edited = repaired
    if factor != 1.:
        _,edited = cad_outputs(repaired,arm,True,factor,"native")
        cut,edit_bounds = fit_length_interval(base,load_garmentcode(edited),caps,arm)
        if edit_bounds:
            edited = native_edges(edited,cut)[0]
        if whole_opening:
            cut,opening_details["edit"] = whole_openings(base,cut,caps,arm,plain=choice in ("staged","repair"),
                                                         factor=factor,keep_floor=whole_opening=="floor",
                                                         length_evidence=length_evidence,program_bounds=apply_dimension)
            edited = native_edges(edited,cut)[0]
    details = {"cad_action":action,"source_order_scores":scores,
               "sleeve_length_intervals_mm":{"repair":repair_bounds,"edit":edit_bounds}}
    if whole_opening:
        details["opening_geometry"] = opening_details
    if apply_dimension:
        details["reference_length_fraction_interval"] = list(length_evidence) if length_evidence else None
    if segment_order:
        details["segment_fraction_errors"] = fractions
    return repaired,edited,details


def run(a):
    suffix = "_specification.json"
    if not a.pattern.name.endswith(suffix):
        raise ValueError(f"Native GarmentCode filenames must end in {suffix}")
    sid = a.pattern.name[:-len(suffix)]
    points = np.load(a.points_mm, allow_pickle=False)
    if (not points.ndim == 2 or points.shape[1] != 3 or not len(points) or
        not np.issubdtype(points.dtype, np.number) or np.iscomplexobj(points) or not np.isfinite(points).all()):
        raise ValueError("Expected a finite N by 3 array of registered cloth points in millimetres")
    if not np.isfinite(a.edit_factor) or a.edit_factor <= 0:
        raise ValueError("The requested fullness multiplier must be positive and finite")
    source = read(a.pattern)
    arm = 10 * yaml.safe_load(a.body_measurements.read_text())["body"]["arm_length"]
    if not np.isfinite(arm) or arm <= 0:
        raise ValueError("Expected a positive native arm length in centimetres")
    three = getattr(a,"action_set","equal-seam") == "gather-and-error"
    precision = getattr(a, "cad_precision", None) or ("native" if three else "printed")
    staged = getattr(a,"staged_equality",False)
    construction = getattr(a,"construction_editor",False)
    preserve = getattr(a,"preserve_admissible",False)
    opening_mode = getattr(a,"whole_opening",None)
    plain_reach = getattr(a,"plain_reach_mm",None)
    if plain_reach is not None and (not opening_mode or plain_reach < 50):
        raise ValueError("A plain reference dimension requires a connected opening and at least 50 mm")
    segment_order = getattr(a,"segment_order",False)
    surface_order = getattr(a,"surface_order",False)
    if surface_order and (not construction or segment_order or preserve):
        raise ValueError("Surface order requires the construction editor and a single order rule")
    if segment_order and (not construction or preserve):
        raise ValueError("Segment order requires the construction editor with the geometric fallback")
    if opening_mode and not construction:
        raise ValueError("Connected sleeve openings require the construction editor")
    if preserve and not construction:
        raise ValueError("Preserving an admissible predecessor requires the construction editor")
    if construction and not (three and staged and precision=="native"):
        raise ValueError("The construction editor requires native four-candidate inference")
    inverse_rule = getattr(a,"inverse_rule","guides")
    if inverse_rule != "guides" and not three:
        raise ValueError("Selecting the sleeve inverse requires gather-and-error actions")
    specs = gather_candidates(source, arm, precision, staged, inverse_rule) if three else candidates(source)[0]
    paths = {}
    for action, spec in specs.items():
        paths[action] = a.work / action / a.pattern.name
        save(paths[action], spec)
    joins = set().union(*(changed_stitches(paths["keep"], path) for name,path in paths.items() if name != "keep"))
    records, costs, quality = {}, {}, {}
    region = np.zeros(len(points), bool)
    if joins:
        meshes, sites, configs = {}, [], []
        for name in paths:
            record, cache = candidate_mesh(a, name, paths[name], getattr(a, name + "_simulation", None))
            configs.append(record["protocol"]["config_sha256"])
            d = record["drape"]
            mesh = Path(d["final_mesh"])
            records[name] = {"record": digest(cache), "mesh": digest(mesh), "pattern": digest(paths[name])}
            quality[name] = {k: d[k] for k in ("static", "body_collisions", "self_collisions")}
            meshes[name] = read_surface(mesh, 10)
            sites.append(cap_sites(mesh, sid, paths[name], joins)[0])
        if len(set(configs)) != 1:
            raise ValueError("Candidate simulations used different material configurations")
        region = cKDTree(np.vstack(sites)).query(points)[0] <= 50
        if region.any():
            costs = {name: float(distances(points[region], mesh).mean()) for name, mesh in meshes.items()}
    margin = costs.get("repair", 0.) - costs.get("keep", 0.) if costs else None
    ranked = sorted(costs, key=costs.get)
    choice = ranked[0] if len(ranked) >= 2 and costs[ranked[0]] < costs[ranked[1]] else None
    result = {"pattern": digest(a.pattern), "measurements": digest(a.body_measurements),
              "points": digest(a.points_mm), "point_count": len(points), "local_points": int(region.sum()),
              "changed_stitches": sorted(joins), "candidates": records, "quality": quality,
              "local_cost_mm": costs, "repair_minus_keep_mm": margin, "action": choice,
              "edit_factor": a.edit_factor, "coordinates": "millimetre-quantized incoming paper pattern"}
    identity = {k:result[k] for k in ("pattern", "measurements", "points", "candidates", "edit_factor")}
    if three:
        if inverse_rule != "guides":
            identity["inverse_rule"] = result["inverse_rule"] = inverse_rule
        identity["action_set"] = "gather-and-error"
        result.update(action_set="gather-and-error", actions={"keep":"retain incoming fullness",
                      "repair":"equalize to the torso", "reduce":"undo a 20 percent cap expansion"},
                      winner_margin_mm=costs[ranked[1]]-costs[ranked[0]] if ranked else None)
        if staged:
            identity["staged_equality"] = True
            result["actions"]["staged"] = "undo a 20 percent expansion before equalizing to the torso"
            result["seam_action"] = "repair" if choice == "staged" else choice
    if precision == "native":
        identity["cad_precision"] = precision
        result["coordinates"] = "native incoming paper pattern"
    if construction:
        identity["construction_editor"] = True
        result["construction_editor"] = True
        if preserve:
            identity["preserve_admissible"] = result["preserve_admissible"] = True
        if opening_mode:
            identity["whole_opening"] = result["whole_opening"] = opening_mode
        if plain_reach is not None:
            identity["plain_reach_mm"] = result["plain_reach_mm"] = plain_reach
        if segment_order:
            identity["segment_order"] = result["segment_order"] = True
        if surface_order:
            identity["surface_order"] = result["surface_order"] = True
    save(a.out / "input.json", identity)
    if choice is not None:
        if construction:
            repaired, edited, details = construction_outputs(specs,choice,arm,a.edit_factor,preserve,opening_mode,segment_order,plain_reach,surface_order)
            result.update(details)
        elif three:
            repaired = specs[choice]
            _, edited = cad_outputs(repaired, arm, True, a.edit_factor, "native")
        else:
            repaired, edited = cad_outputs(source, arm, choice == "keep", a.edit_factor, precision)
        for name, pattern in (("repair", repaired), ("edit", edited)):
            path = a.out / name / a.pattern.name
            save(path, pattern)
            result[name + "_sha256"] = digest(path)
    save(a.out / "decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pattern", "body-measurements", "points-mm", "work", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("keep-simulation", "repair-simulation", "reduce-simulation", "staged-simulation",
                 "config", "texture", "system-dir"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve())
    parser.add_argument("--edit-factor", type=float, default=1.1)
    parser.add_argument("--action-set", choices=("equal-seam","gather-and-error"), default="equal-seam")
    parser.add_argument("--staged-equality", action="store_true",
                        help="Also simulate removing the added fullness before matching the armhole.")
    parser.add_argument("--construction-editor", action="store_true",
                        help="Use the preceding gathered cut to select and place the equal-length CAD edit.")
    parser.add_argument("--preserve-admissible",action="store_true",
                        help="Keep the observed predecessor when all four simple sleeves admit the draft.")
    parser.add_argument("--whole-opening",choices=("midpoint","floor"),help="Redraft connected cap edges, including cross-shoulder seams.")
    parser.add_argument("--plain-reach-mm",type=int,help="Right-front plain reference sleeve: longitudinal distance from hem to near end of opening, rounded to millimetres.")
    parser.add_argument("--surface-order",action="store_true",help="Use the direct or staged candidate chosen by the observed drape as the CAD edit order.")
    parser.add_argument("--inverse-rule",choices=("guides","seams","fractions"),default="guides",
                        help="Rank possible undamaged sleeves using placement guides, adjacent seam lengths, or stitch fractions.")
    parser.add_argument("--segment-order",action="store_true",help="Choose the gathered predecessor using sleeve-to-bodice segment fractions.")
    parser.add_argument("--cad-precision", choices=("printed","native"),
                        help="Apply the selected action to printed coordinates or to the original native cut.")
    args = parser.parse_args()
    caches = [args.keep_simulation, args.repair_simulation]
    if args.action_set == "gather-and-error":
        caches.append(args.reduce_simulation)
    elif args.reduce_simulation:
        parser.error("--reduce-simulation requires the three-action candidate set")
    if args.staged_equality:
        if args.action_set != "gather-and-error":
            parser.error("--staged-equality requires --action-set gather-and-error")
        caches.append(args.staged_simulation)
    elif args.staged_simulation:
        parser.error("--staged-simulation requires --staged-equality")
    if any(caches) and not all(caches):
        parser.error("Supply an existing simulation record for every candidate or use fresh simulations")
    if not args.keep_simulation and not all((args.config, args.texture, args.system_dir)):
        parser.error("Fresh simulations require --config, --texture and --system-dir")
    args.idle_card = True
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / "candidate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(run(args), indent=2))
