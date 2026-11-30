"""Compare plain-sleeve repair and editing against independently redrafted and simulated targets."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import yaml
from scipy.spatial import cKDTree
from compare_drape_surfaces import read_surface, sample_points
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from export_repair_spec import native_edges
from fit_whole_sleeve_opening import opening, whole_openings
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import cad_outputs, gather_candidates, save
from run_paired_drape import compute
from score_cap_local_surfaces import cap_sites
from select_native_cap_anchor import family
from sewable.core.pattern import load_garmentcode
from test_visible_cap_scan import distances
from transfer_sleeve_witnesses import cap_edges


def run(a):
    # Select in registration order using only the incoming cut and body.
    eligible = 0
    for gid in read(a.registration)["cases"]:
        sid = gid.split("__")[-1]
        folder = a.dataset.joinpath(*gid.split("__"))
        filename = sid+"_specification.json"
        source = read(folder/filename)
        native = load_garmentcode(source)
        caps = list(cap_edges(canonical(native)).values())
        body = folder/(sid+"_body_measurements.yaml")
        arm = 10*yaml.safe_load(body.read_text())["body"]["arm_length"]
        torso = {t[0] for s,t in caps}
        if any(fit and len(fit["edges"])>1 for fit in
               (opening(native,s[0],torso,arm) for s,t in caps)):
            if eligible == a.eligible_index:
                break
            eligible += 1
    else:
        raise ValueError("Requested compatible garment exceeds the registered roster")
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/"protocol.json",{"id":gid,"registration":digest(a.registration),"source":digest(Path(__file__)),
         "input":digest(folder/filename),"simulation":digest(a.config),"texture":digest(a.texture),
         "selection":"registered order among supported multi-edge openings","eligible_index":a.eligible_index,
         "primary":"connected candidate has lower mean local target-to-surface distance for both repeats of repair and edit",
         "given":"plain intent and order supplied; extra 20 percent midpoint damage; same inferred predecessor for both editors"})
    cfg = yaml.safe_load(a.config.read_text())
    published = simulation_settings(folder.parent/"dataset_properties_default_body.yaml")
    cfg["sim"]["config"]["material"]["garment_edge_ke"] = published["material"]["garment_edge_ke"]
    if cfg["sim"]["config"]!=published:
        raise ValueError("Simulation differs beyond the calibrated material")
    # JSON is a YAML subset and can be read by the native solver.
    material = a.out/"material.yaml"
    save(material,cfg)
    setup = SimpleNamespace(config=material,texture=a.texture,system_dir=a.system_dir,body_measurements=body,idle_card=True)
    fault = native_edges(source,family(native,caps,1.2,(0,))[0])[0]
    base = gather_candidates(fault,arm,"native")["reduce"]
    raw = load_garmentcode(base)
    repaired, _ = cad_outputs(base,arm,False,1.,"native")
    _, edited = cad_outputs(repaired,arm,True,1.1,"native")
    rows = {}
    for task,spec,ratio in (("repair",repaired,1.),("edit",edited,1.1)):
        cut,_ = whole_openings(raw,load_garmentcode(spec),caps,arm,plain=True,factor=ratio)
        specs = {"target":native_spec(gid,folder,ratio), "previous":spec, "connected":native_edges(spec,cut)[0]}
        for repeat in range(2):
            row = rows[f"{task}/{repeat}"] = {"pass":False}
            meshes = {}
            for name,pattern in specs.items():
                dest = a.out/task/name
                dest.mkdir(parents=True,exist_ok=True)
                path = dest/filename
                registered_spec(path,pattern,create=True)
                trial = dest/str(repeat)
                stamp = {"pattern":digest(path),"material":digest(material),"repeat":repeat}
                result = trial/"result.json"
                if not result.exists():
                    save(result,dict(protocol=stamp,**compute(path,None,trial,setup)))
                rec = read(result)
                if rec["protocol"]!=stamp:
                    raise ValueError("Stored simulation inputs changed")
                if rec.get("failure"):
                    row[name] = {"failure":rec["failure"]}
                    continue
                drape = rec["drape"]
                meshes[name] = Path(drape["final_mesh"])
                row[name] = {k:drape[k] for k in ("static","body_collisions","self_collisions")}
                row[name]["boundary_mm"] = max_difference(load_garmentcode(pattern),load_garmentcode(specs["target"]))
            if len(meshes)!=3 or len({digest(f) for f in meshes.values()})!=3:
                continue
            seed = int.from_bytes(hashlib.sha256(f"{gid}/{task}/{repeat}".encode()).digest()[:4],"big")
            pts = sample_points(read_surface(meshes["target"],10),2000,seed)
            sites,_ = cap_sites(meshes["target"],sid,a.out/task/"target"/filename)
            local = cKDTree(sites).query(pts)[0]<=50
            row["local_points"] = int(local.sum())
            if not local.any():
                continue
            for name in ("previous","connected"):
                ds = distances(pts,read_surface(meshes[name],10))
                row[name].update(local_mm=float(ds[local].mean()),global_mm=float(ds.mean()))
            row["pass"] = row["connected"]["local_mm"]<row["previous"]["local_mm"]
    save(a.out/"summary.json",{"id":gid,"rows":rows,"passed":sum(v["pass"] for v in rows.values())})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("registration","dataset","config","texture","system-dir","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--eligible-index",type=int,default=0,help="Zero-based index among the compatible registered donors.")
    run(p.parse_args())
