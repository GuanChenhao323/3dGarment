"""Test the same four full-precision cuts on two fixed material triangulations."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from score_released_routed_seams import curve_distance, release_curves
from test_frozen_seam_memory import sha
from trace_draped_seams import extract_curves, read_obj


def native_support(source, raw, action):
    diffs = []
    pristine, incoming, output = [json.loads(f.read_text()) for f in (source, raw, action)]
    scale = 1000 / pristine["properties"]["units_in_meter"]
    for name, panel in pristine["pattern"]["panels"].items():
        a, b, c = [np.array(obj["pattern"]["panels"][name]["vertices"]) * scale
                   for obj in (pristine, incoming, output)]
        dirty = np.linalg.norm(a - b, axis=1) > 1e-7
        moved = np.linalg.norm(b - c, axis=1) > 1e-7
        for i in np.flatnonzero(dirty | moved):
            diffs.append(dict(panel=name, index=int(i), needed=(a-b)[i].tolist(),
                              action=(c-b)[i].tolist(), error=float(np.linalg.norm((c-a)[i]))))
    return diffs


def run(args):
    root = args.study / "5"
    gid, = json.loads((args.study / "protocol.json").read_text())["ids"]
    batch, body, sid = gid.split(":")[0].split("__")
    folder = args.dataset / batch / body / sid
    release = folder / (sid + "_sim.ply")
    args.config = folder.parent / ("dataset_properties_" + body + ".yaml")
    specs = {a: root / "specs" / a / (sid + "_specification.json") for a in ("raw", "all_marks", "current_labels")}
    specs["clean"] = specs["clean_repeat"] = folder / (sid + "_specification.json")
    source_paths = {n: Path(json.loads((root / n / "result.json").read_text())["drape"]["final_mesh"])
                    for n in ("native", "raw")}
    case = json.loads((args.assembly / "position_5.json").read_text())
    initial = extract_curves(source_paths["native"].parent, sid, include_rest=True)
    ref, failed = release_curves(folder, sid, {k: initial[k][0] for k in case["stitches"]})
    if failed or not ref:
        raise ValueError("No matched release curve")
    args.out.mkdir(exist_ok=True, parents=True)
    record_json(args.out / "protocol.json", dict(id=gid, script=sha(Path(__file__)),
                release=sha(release), config=sha(args.config), specs={k:sha(f) for k,f in specs.items()},
                donor={k:sha(f) for k,f in source_paths.items()},
                supports={k:native_support(specs["clean"], specs["raw"], specs[k]) for k in specs}))
    rows = []
    for mesh, donor in source_paths.items():
        reference = None
        for arm in ("clean", "clean_repeat", "raw", "all_marks", "current_labels"):
            dst = args.out / mesh / arm
            result = compute(specs[arm], release, dst, args, source_drape=donor, continue_drape=False)
            record_json(dst / "result.json", result)
            phys = result.get("drape", {})
            row = dict(mesh=mesh, arm=arm, static=phys.get("static"), body=phys.get("body_collisions"),
                       self_intersections=phys.get("self_collisions"), release_curve_mm="", release_surface_mm="",
                       matched_curve_mm="", material_point_mean_mm="", points="", failure=result.get("failure",""))
            if phys:
                path = Path(phys["final_mesh"])
                pts, faces = read_obj(path)
                curves = extract_curves(path.parent, sid)
                if arm == "clean":
                    reference = pts, faces, curves
                if reference is not None:
                    if not np.array_equal(reference[1], faces) or pts.shape != reference[0].shape:
                        raise ValueError("Different material mesh in fixed comparison")
                    row["points"] = len(pts)
                    row["material_point_mean_mm"] = np.linalg.norm(pts - reference[0], axis=1).mean()
                    if ref.keys() <= curves.keys() and ref.keys() <= reference[2].keys():
                        row["matched_curve_mm"] = np.mean([curve_distance(curves[k], reference[2][k]) for k in ref])
                if ref.keys() <= curves.keys():
                    row["release_curve_mm"] = np.mean([curve_distance(curves[k], ref[k]) for k in ref])
                if "distance" in result:
                    row["release_surface_mm"] = np.mean([result["distance"][k]["mean_mm"] for k in
                                                         ("candidate_to_reference","reference_to_candidate")])
            rows.append(row)
            print(row, flush=True)
    with (args.out/"aggregate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study","assembly","dataset","texture","system-dir","out"):
        cli.add_argument("--"+name, type=Path, required=True)
    run(cli.parse_args())
