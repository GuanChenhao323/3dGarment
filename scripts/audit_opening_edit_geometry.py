"""Trace native drafting accuracy and crossed sleeve boundaries through repair and editing."""

import argparse
from pathlib import Path

import yaml
from bound_outline_correspondence import panel_bounds
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from export_repair_spec import native_edges
from fit_whole_sleeve_opening import opening, plain_reference_interval, whole_openings
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import cad_outputs, gather_candidates, save
from select_native_cap_anchor import family
from sewable.compile.geom import self_intersections
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure
from transfer_sleeve_witnesses import cap_edges


def case(args, gid, archived):
    folder = args.dataset.joinpath(*gid.split("__"))
    filename = folder.name + "_specification.json"
    release = read(folder / filename)
    src = native_spec(gid, folder, None) if args.program_source else release
    original = load_garmentcode(src)
    release_error = max_difference(original, load_garmentcode(release))
    caps = list(cap_edges(canonical(original)).values())
    sleeves = sorted({s[0] for s, _ in caps})
    arm = 10 * yaml.safe_load((folder / (folder.name + "_body_measurements.yaml")).read_text())["body"]["arm_length"]
    anchor = getattr(args, "anchor", 0)
    fault = native_edges(src, family(original, caps, 1.2, (anchor,))[anchor])[0]
    base = src if args.native_predecessor else gather_candidates(fault, arm, "native", inverse_rule=getattr(args,"inverse_rule","guides"))["reduce"]
    raw = load_garmentcode(base)
    repair, _ = cad_outputs(base, arm, False, 1., "native")
    _, edit = cad_outputs(repair, arm, True, 1.1, "native")
    length_evidence = None
    measured = None
    plain = native_spec(gid, folder, 1.)
    if args.reference_reach:
        name = "right_sleeve_f"
        torso = {t[0] for s, t in caps}
        fit = opening(raw, name, torso, arm)
        if fit and any((q := opening(raw, n, torso, arm)) and q["clamped"] for n in sleeves):
            ref = load_garmentcode(plain)
            ref_fit = opening(ref, name, torso, arm)
            if ref_fit:
                # Only this one scalar passes from the native reference to the editor.
                measured = int(round(abs(ref.panels[name].vertices[ref_fit["near"],0] - ref_fit["hem_x"])))
                length_evidence = plain_reference_interval(raw, caps, arm, measured)
    rows = {}
    for task, prior, ratio in (("repair", repair, 1.), ("edit", edit, 1.1)):
        q, _ = whole_openings(raw, load_garmentcode(prior), caps, arm, plain=True, factor=ratio,
                              length_evidence=length_evidence, program_bounds=args.reference_reach or args.program_bounds)
        target = plain if ratio == 1. else native_spec(gid, folder, ratio)
        ref = load_garmentcode(target)
        for method, spec in (("target", target), ("previous", prior), ("connected", native_edges(prior, q)[0])):
            if archived:
                registered_spec(archived / task / method / filename, spec)
            pattern = load_garmentcode(spec)
            checks = measure(spec, ref, 1.)
            crossings = {n: len(self_intersections(pattern.panels[n].outline(.1))) for n in sleeves}
            boundary = max_difference(pattern, ref)
            rows[f"{task}/{method}"] = {"crossings": crossings, "boundary_mm": boundary, **checks,
                  "pass": bool(not any(crossings.values()) and boundary <= 3. and checks["cap_and_joins"])}
            if args.bound:
                bounds = panel_bounds(pattern, ref)
                row = rows[f"{task}/{method}"]
                row["panels"] = bounds
                row["certified_pass"] = bool(row["pass"] and max(v["upper_mm"] for v in bounds.values()) <= 3.)
    return {"id": gid, "release": digest(folder / filename), "release_to_source_sampled_mm": release_error,
            "predecessor_sampled_mm": max_difference(raw, original),
            "reference_reach_mm": measured, "length_fraction_interval": length_evidence,
            "verified_against_simulator_inputs": bool(archived), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "registration", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--drape", action="append", default=[], type=Path)
    parser.add_argument("--native-predecessor", action="store_true", help="Supply the original undamaged gathered cut")
    parser.add_argument("--program-source", action="store_true", help="Use the unchanged seeded redraft as the starting cut")
    parser.add_argument("--bound", action="store_true", help="Bound continuous parametric outline displacement to 0.001 mm")
    parser.add_argument("--reference-reach", action="store_true", help="Give clamped openings one right-front longitudinal dimension from the plain reference")
    parser.add_argument("--program-bounds", action="store_true", help="Constrain clamped sleeves by legal length fractions and observed cuff depth")
    parser.add_argument("--anchor", type=int, choices=(0,1), default=0, help="Inject midpoint (0) or upper (1) damage")
    parser.add_argument("--inverse-rule", choices=("guides","seams","fractions"), default="guides")
    args = parser.parse_args()
    ids = read(args.registration)["cases"]
    if args.drape and (args.anchor != 0 or args.inverse_rule != "guides"):
        raise ValueError("The archived drape used midpoint damage and the original inverse rule")
    drapes = {read(d / "protocol.json")["id"]: d for d in args.drape}
    if len(drapes) != len(args.drape) or not drapes.keys() <= set(ids) or (drapes and any((args.native_predecessor, args.program_source, args.reference_reach, args.program_bounds))):
        raise ValueError("Invalid drape controls")
    save(args.out / "protocol.json", {"source": digest(Path(__file__)), "registration": digest(args.registration),
         "reference": "staged 20% fault; supplied plain intent", "anchor": args.anchor, "inverse_rule": args.inverse_rule,
         "drapes": {k: digest(v / "protocol.json") for k, v in drapes.items()},
         "native_predecessor": args.native_predecessor, "program_source": args.program_source, "bound": args.bound,
         "reference_reach": args.reference_reach, "program_bounds": args.program_bounds or args.reference_reach,
         "primary": "both complete outlines and cap lengths within 3mm, preserve target-valid joins, no proper sleeve-outline crossings",
         "intersection_test": "all four sleeve panels; subdivide curves at 0.1mm chord tolerance"})
    results = []
    for gid in ids:
        path = args.out / (gid.split("__")[-1] + ".json")
        if not path.exists():
            save(path, case(args, gid, drapes.get(gid)))
        results.append(read(path))
    summary = {}
    for method in ("target", "previous", "connected"):
        pairs = [[item["rows"][f"{task}/{method}"] for task in ("repair", "edit")] for item in results]
        summary[method] = {"complete": sum(all(r["pass"] for r in pair) for pair in pairs),
                           "with_crossing": sum(any(any(r["crossings"].values()) for r in pair) for pair in pairs),
                           "joint_by_design": [all(r["pass"] for r in pair) for pair in pairs]}
    save(args.out / "summary.json", {"n": len(results), "methods": summary})
