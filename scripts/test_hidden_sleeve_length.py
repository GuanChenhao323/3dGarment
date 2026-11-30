"""Look for identical native garments with different responses to removing authored gathers."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from replay_native_gather_edits import topology
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


MULTIPLIERS = (.8, 1., 1.05)


def solver_hash(spec):
    # Only enumeration of independent stitches is normalized. Their orientations,
    # panel placement, edge controls and every other native field remain in the hash.
    pattern = spec["pattern"]
    stitches = sorted(pattern["stitches"], key=lambda s: json.dumps(s, sort_keys=True))
    record = {**spec, "pattern": {**pattern, "stitches": stitches}}
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def case(gid, dataset, multipliers=MULTIPLIERS):
    sid = gid.split("__")[-1]
    folder = dataset.joinpath(*gid.split("__"))
    params = folder / (sid + "_design_params.yaml")
    design = yaml.safe_load(params.read_text())["design"]
    sides = [design] + ([design["left"]] if design["left"]["enable_asym"]["v"] else [])
    lengths = [side["sleeve"]["length"] for side in sides]
    entries, drafts = {}, {}
    for ratio in multipliers:
        values = [p["v"] * ratio for p in lengths]
        if any(not p["range"][0] <= x <= p["range"][1] for p, x in zip(lengths, values)):
            continue
        raw = native_spec(gid, folder, None, length_multiplier=ratio)
        plain = native_spec(gid, folder, 1., length_multiplier=ratio)
        key = str(ratio)
        entries[key] = {"parameters": values, "source": solver_hash(raw), "plain": solver_hash(plain)}
        drafts[key] = load_garmentcode(plain)
    pairs = []
    for a, b in combinations(entries, 2):
        if entries[a]["source"] != entries[b]["source"]:
            continue
        p, q = drafts[a], drafts[b]
        if topology(p) != topology(q):
            pairs.append({"pair": [a,b], "target_topology_changed": True})
            continue
        caps = list(cap_edges(canonical(p)).values())
        err = np.linalg.norm(samples(p) - samples(q), axis=1)
        # The boundary sampler uses four points on each edge, in sorted panel order.
        panels = np.repeat([n for n in sorted(p.panels) for e in p.panels[n].edges], 4)
        sleeve = np.isin(panels, [s[0] for s,t in caps])
        pairs.append({"pair": [a,b], "max_boundary_mm": float(err.max()),
                      "max_sleeve_mm": float(err[sleeve].max()), "other_max_mm": float(err[~sleeve].max()),
                      "cap_length_difference_mm": max(abs(p.edge(s).length()-q.edge(s).length()) for s,t in caps)})
    separation = max((r["max_boundary_mm"] for r in pairs if "max_boundary_mm" in r), default=0.)
    return {"id":gid,"design":digest(params),"body":digest(folder/(sid+"_body_measurements.yaml")),
            "variants":entries,"identical_source_pairs":pairs,"worst_case_lower_bound_mm": separation/2}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cohort", "dataset", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    groups = read(args.cohort)
    args.out.mkdir(exist_ok=True, parents=True)
    record_json(args.out / "protocol.json", {"roster": digest(args.cohort), "source": digest(Path(__file__)),
                "native": digest(Path(__file__).with_name("estimate_cap_fullness_from_surface.py")),
                "multipliers": list(MULTIPLIERS), "primary": "identical normalized source file and more than 6 mm between plain edits"})
    for block in ("development","independent"):
        dest = args.out / block
        dest.mkdir(exist_ok=True)
        bounds = []
        for gid in groups[block]:
            path = dest / (gid.split("__")[-1] + ".json")
            if not path.exists():
                record_json(path, case(gid, args.dataset))
            result = read(path)
            if result["id"] != gid:
                raise ValueError("Cached garment changed")
            bounds.append(result["worst_case_lower_bound_mm"])
        record_json(dest / "summary.json", {"n": len(bounds), "over_3mm": sum(v>3 for v in bounds),
                    "nonzero": sum(v>1e-6 for v in bounds), "largest_lower_bound_mm": max(bounds)})
