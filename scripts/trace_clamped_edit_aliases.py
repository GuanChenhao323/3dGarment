"""Find legal, indistinguishable histories for failures of the paired-source complete-opening editor."""

import argparse
from pathlib import Path

from bound_outline_correspondence import panel_bounds
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import save
from select_native_cap_anchor import family
from sewable.core.pattern import load_garmentcode
from test_hidden_sleeve_length import case, solver_hash
from transfer_sleeve_witnesses import cap_edges


def damaged_hash(spec):
    pattern = load_garmentcode(spec)
    caps = list(cap_edges(canonical(pattern)).values())
    damaged = family(pattern, caps, 1.2, (0,))[0]
    return solver_hash(native_edges(spec, damaged)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "dataset", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.cohort / "protocol.json")
    if not protocol["program_source"] or protocol["native_predecessor"] or not protocol["bound"]:
        raise ValueError("Expected inferred predecessor on paired native sources with continuous outline scores")
    grid = [.5, .8, 1., 1.05, 1.2]
    cases = [read(f) for f in sorted(args.cohort.glob("rand*.json"))]
    if len(cases) != read(args.cohort / "summary.json")["n"]:
        raise ValueError("Incomplete cohort")
    ids = [r["id"] for r in cases if not all(r["rows"][t + "/connected"]["certified_pass"] for t in ("repair", "edit"))]
    save(args.out / "protocol.json", {"source": digest(Path(__file__)), "cohort": digest(args.cohort / "summary.json"),
         "selected": ids, "grid": grid, "question": "does the actual history have another legal native parameter value with identical observed damage and divergent targets?"})
    summary = {}
    for gid in ids:
        folder = args.dataset.joinpath(*gid.split("__"))
        audit = case(gid, args.dataset, grid)
        matches = []
        for row in audit["identical_source_pairs"]:
            if "1.0" not in row["pair"]:
                continue
            scale = float(next(x for x in row["pair"] if x != "1.0"))
            first = native_spec(gid, folder, None)
            other = native_spec(gid, folder, None, length_multiplier=scale)
            first_hash = damaged_hash(first)
            if first_hash != damaged_hash(other):
                continue
            proof = {"alternative_scale": scale, "damaged_sha256": first_hash,
                     "source_sha256": solver_hash(first), "target_separation_mm": {}}
            for label, factor in (("repair", 1.), ("edit", 1.1)):
                a = load_garmentcode(native_spec(gid, folder, factor))
                b = load_garmentcode(native_spec(gid, folder, factor, length_multiplier=scale))
                bounds = panel_bounds(a, b)
                proof["target_separation_mm"][label] = max(p["lower_mm"] for p in bounds.values())
            matches.append(proof)
        save(args.out / (folder.name + ".json"), {"id": gid, "trace": audit, "matches": matches})
        summary[gid] = {t: max((r["target_separation_mm"][t] / 2 for r in matches), default=0.) for t in ("repair", "edit")}
    save(args.out / "summary.json", {"n": len(ids), "worst_history_lower_bounds_mm": summary})
