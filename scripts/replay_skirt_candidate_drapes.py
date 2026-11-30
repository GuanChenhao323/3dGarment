"""Use independently simulated executable skirt actions as references for the same frozen cut."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from compare_drape_surfaces import read_surface
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import registered_spec
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from run_paired_drape import compute
from sewable.core.pattern import load_garmentcode
from test_skirt_boundary_evidence import boundary_loops, change_width, interfaces


def descriptor(result):
    if result.get("failure"):
        return None
    mesh = Path(result["drape"]["final_mesh"])
    loops = boundary_loops(read_surface(mesh, 10))
    if loops and loops[0]["simple"]:
        return {**loops[0], "sha256": digest(mesh), "static": result["drape"]["static"]}


def choose(candidates, observation, keys):
    if observation is None or any(c is None for c in candidates.values()):
        return None
    distances = {name: np.linalg.norm([c[k]-observation[k] for k in keys]) for name,c in candidates.items()}
    return None if distances["keep"] == distances["undo"] else min(distances, key=distances.get)


def run(args):
    registration = read(args.study/"protocol.json")
    protocol = {"ids": registration["ids"], "study": digest(args.study/"protocol.json"),
         "source": digest(Path(__file__)), "candidate_repeats": 1, "target_repeats": 2,
         "scores": "absolute length, absolute registered height, equal-weight Euclidean length and height in millimetres",
         "primary": "correct action and both CAD grades, separate original target runs"}
    if args.material_reference:
        protocol["candidate_material_reference"] = digest(args.material_reference)
    save(args.out/"protocol.json", protocol)
    all_rows = []
    for gid in registration["ids"]:
        sid = gid.split("__")[-1]
        study = args.study/sid
        incoming = read(study/(sid+"_specification.json"))
        trace = read(study/"trace.json")
        if digest(study/(sid+"_specification.json")) != trace["incoming_sha256"]:
            raise ValueError("Frozen input changed")
        cut = load_garmentcode(incoming)
        undo = native_edges(incoming, change_width(cut, interfaces(cut), 1/registration.get("gather_ratio",1.2)))[0]
        body = args.dataset.joinpath(*gid.split("__"), sid+"_body_measurements.yaml")
        material = study/"material.yaml"
        if args.material_reference:
            config = yaml.safe_load(material.read_text())
            published = simulation_settings(args.material_reference)
            config["sim"]["config"]["material"]["garment_edge_ke"] = published["material"]["garment_edge_ke"]
            if config["sim"]["config"] != published:
                raise ValueError("Candidate material reference differs beyond bending stiffness")
            material = args.out/sid/"candidate_material.yaml"
            save(material,config)
        setup = SimpleNamespace(config=material, texture=args.texture,
                                system_dir=args.system_dir, body_measurements=body, idle_card=True)
        refs = {}
        for name, draft in (("keep", incoming), ("undo", undo)):
            dest = args.out/sid/name
            dest.mkdir(parents=True,exist_ok=True)
            path = dest/(sid+"_specification.json")
            registered_spec(path,draft,create=True)
            stamp = {"cut": digest(path), "material": digest(setup.config), "texture": digest(args.texture)}
            result = dest/"result.json"
            if not result.exists():
                save(result, dict(stamp=stamp, **compute(path,None,dest/"simulation",setup)))
            record = read(result)
            if record["stamp"] != stamp:
                raise ValueError("Reference inputs changed")
            refs[name] = descriptor(record)
        rows = []
        for observation in trace["observations"]:
            truth = observation["truth"]
            rep = str(observation["repeat"])
            rel = Path(sid)/truth/rep/"result.json"
            path = next((base/rel for base in [args.study,*args.previous] if (base/rel).is_file()),None)
            if path is None:
                raise FileNotFoundError(rel)
            record = read(path)
            if record["stamp"]["source"] != digest(study/truth/(sid+"_specification.json")):
                raise ValueError("Target cut changed")
            observed = descriptor(record)
            predictors = {"flat_length": observation["choice"]}
            for name, keys in (("draped_length",["length_mm"]), ("draped_height",["height_mm"]),
                               ("draped_both",["length_mm","height_mm"])):
                predictors[name] = choose(refs,observed,keys)
            row = {"truth": truth, "repeat": rep, "observed": observed, "choices": predictors,
                   "joint": {k: v==truth and observation["supplied_joint"] for k,v in predictors.items()}}
            rows.append(row)
        save(args.out/sid/"scores.json",{"candidates": refs, "rows": rows})
        all_rows.extend(rows)
    save(args.out/"summary.json", {k: sum(r["joint"][k] for r in all_rows) for k in all_rows[0]["joint"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","study","out","texture","system-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--previous",type=Path,nargs="*",default=[])
    p.add_argument("--material-reference",type=Path,help="Released batch settings for candidate drapes only")
    run(p.parse_args())
