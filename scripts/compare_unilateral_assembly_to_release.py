"""Compare each completed repair on the unilateral cohort to the independent released source drape."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_frozen_native_side_intents import SIDES, samples
from calibrate_full_sleeve_edges import ordered_curves
from drape_transverse_sleeve_repair import read_seams
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from restore_marked_sleeve_curves import cap_refs
from score_released_routed_seams import curve_distance, release_curves
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def assess(a):
    study = read(a.assembly / "protocol.json")
    materials = read(a.surfaces / "protocol.json")
    rank = study["rank"]
    if (
        study["avatar"] != digest(a.avatar / "protocol.json")
        or digest(a.assembly / "routes.csv") != study["routes"]
        or materials["edits"] != study["edits"]
    ):
        raise ValueError("Different physical study")
    (_, info) = samples(a.clean)
    folder = a.dataset.joinpath(*list(info)[rank - 1].split("__"))
    sid = folder.name
    checks = materials["materials"][str(rank)]
    target = next(r for r in table(a.avatar / "scores.csv") if int(r["rank"]) == rank)
    if target["valid"] != "1" or any(
        digest(folder / (sid + suffix)) != checks[k]
        for k, suffix in (
            ("pose", "_sim.ply"),
            ("box", "_boxmesh.ply"),
            ("source", "_specification.json"),
        )
    ):
        raise ValueError("Released surface or original paper changed")
    routes = [r for r in table(a.assembly / "routes.csv") if r["step"] == "repair"]
    compare_repair_routes(a.assembly, folder, rank, routes)


def compare_repair_routes(assembly, folder, rank, routes):
    sid = folder.name
    original = folder / (sid + "_specification.json")
    source = read(original)
    ref = routes[0]["reference"]
    plans = [{"method": "source", "changed": "", "cut": ref}] + routes
    pp = assembly / "cuts" / ref / original.name
    source["pattern"]["panel_order"] = [
        k for k in source["pattern"]["panel_order"] if k is not None
    ]
    source.setdefault("parameters", {})
    source.setdefault("parameter_order", [])
    if source != read(pp):
        raise ValueError("Repair-stage reference differs from original paper")
    roles = {}
    pat = load_garmentcode(source)
    for name, (_, i) in cap_refs(pat).items():
        panel = pat.panels[name]
        roles[name] = (
            name,
            len(panel.edges) - 1 - i if panel.meta.get("reversed") else i,
        )
    scale = load_yaml(assembly / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    published, missing = release_curves(folder, sid, ordered_curves(pp, scale, roles))
    complete = not missing and len(published) == 4
    solver = {r["cut"]: r for r in table(assembly / "assemblies.csv")}
    distances = {}
    rows = []
    for r in plans:
        cut = r["cut"]
        if cut not in solver:
            continue
        valid = solver[cut]["valid"] == "1"
        if cut not in distances and valid and complete:
            p = assembly / "cuts" / cut
            mesh = Path(read(p / "0/drape.json")["final_mesh"])
            if not mesh.resolve().is_relative_to((p / "0").resolve()):
                raise ValueError("Unregistered output")
            with TemporaryDirectory(dir=assembly) as tmp:
                cold = read_seams(read(p / original.name), mesh, scale, Path(tmp))
            distances[cut] = {
                s: float(
                    np.mean(
                        [
                            curve_distance(cold[k], published[k])
                            for k in (s + "_sleeve_f", s + "_sleeve_b")
                        ]
                    )
                )
                for s in SIDES
            }
        rows.append(
            {
                "rank": rank,
                "method": r["method"],
                "damage": r["changed"],
                "cut": cut,
                "valid_cold": int(valid),
                "matched_cap_curves": len(published),
                "valid_pair": int(valid and complete),
                **{s + "_cap_mm": distances.get(cut, {}).get(s) for s in SIDES},
            }
        )
    atomic_table(assembly / "release_cap_scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "dataset", "surfaces", "avatar", "assembly"):
        p.add_argument(k, type=Path)
    assess(p.parse_args())
