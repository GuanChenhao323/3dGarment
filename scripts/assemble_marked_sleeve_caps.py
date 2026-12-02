"""Trace two marked sleeve redrafts into material-verified, sewn 3D box meshes."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from assemble_routed_seam_memory import assemble
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from native_stitch_indices import load_indexed_native
from probe_cap_anchor_ambiguity import max_difference
from restore_marked_sleeve_curves import cap_refs, restore
from score_released_routed_seams import curve_distance, release_curves
from test_marked_sleeve_continuation import capture


def seam_ids(spec):
    p, idx = load_indexed_native(spec)
    refs = cap_refs(p)
    ids = {
        name: j for name, r in refs.items() for j, s in idx.items() if r in (s.a, s.b)
    }
    if ids.keys() != refs.keys() or len(set(ids.values())) != 4:
        raise ValueError("Ambiguous cap stitch indices")
    return p, ids


def build(spec, tmp, sid, res):
    path = tmp / (sid + "_specification.json")
    path.write_text(json.dumps(spec, allow_nan=False))
    _, lines = assemble(path, res)
    pattern, ids = seam_ids(spec)
    return pattern, ids, {name: lines[i] for name, i in ids.items() if i in lines}


def case(a, reg, rank, tmp):
    gid = reg["cases"][rank - 1]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    source = folder / (sid + "_specification.json")
    if digest(source) != reg["native"][gid]["spec_hash"]:
        raise ValueError("Released cut changed")
    res = yaml.safe_load(
        (folder.parent / "dataset_properties_default_body.yaml").read_text()
    )["sim"]["config"]["resolution_scale"]
    ref = read(source)
    target, ids, curves = build(ref, tmp, sid, res)
    confirmed, missing = release_curves(
        folder, sid, {ids[k]: v for k, v in curves.items()}
    )
    if missing or len(confirmed) != 4:
        raise ValueError(
            "Could not verify all four reference polylines on the released mesh"
        )
    native = native_spec(gid, folder, None)
    marks = capture(target, (1 / 3, 2 / 3), arc=True)
    for method, budget in (("native", None), ("fixed", 0.0), ("band", 1.5)):
        draft, states = (
            restore(native, marks, tolerance=budget)
            if budget is not None
            else (native, {})
        )
        for placement in ("native", "released"):
            spec = deepcopy(draft)
            if placement == "released":
                for name, panel in spec["pattern"]["panels"].items():
                    for k in ("translation", "rotation"):
                        panel[k] = ref["pattern"]["panels"][name][k]
            pat, _, lines = build(spec, tmp, sid, res)
            for name, line in curves.items():
                yield {
                    "rank": rank,
                    "method": method,
                    "placement": placement,
                    "panel": name,
                    "source_verified": int(ids[name] in confirmed),
                    "outline_mm": max_difference(pat, target),
                    "fit_failures": sum(not v for v in states.values()),
                    "assembly_curve_mm": curve_distance(line, lines[name])
                    if name in lines
                    else None,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "dataset", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = []
    reg = read(a.registry)
    for rank in (14, 17):
        with TemporaryDirectory(dir=a.out.parent) as tmp:
            rows.extend(case(a, reg, rank, Path(tmp)))
    if len(rows) != 48:
        raise ValueError("Incomplete material assembly comparison")
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
