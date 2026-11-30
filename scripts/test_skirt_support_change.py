"""Re-drape the same cut on a narrower lower-body form and remeasure its hem."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import igl
import numpy as np
import trimesh
import yaml

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from replay_skirt_candidate_drapes import descriptor
from resolve_sleeve_from_drape import save
from run_paired_drape import compute
from test_selective_skirt_measurement import choose_lower


def form(a, percent):
    dest = a.out / f"form_{percent}"
    dest.mkdir(parents=True, exist_ok=True)
    v, f = igl.read_triangle_mesh(str(a.body))
    params = yaml.safe_load(a.measurements.read_text())
    body = params["body"]
    waist = (body["height"] - body["head_l"] - body["waist_line"]) / 100
    ramp = np.clip((waist-v[:,1])/.1, 0, 1)
    groups = read(a.labels)
    ramp[groups["left_arm"] + groups["right_arm"]] = 0
    v[:,[0,2]] *= (1 - ramp*(1-percent/100))[:,None]
    mesh = dest/"form.ply"
    encoded = trimesh.Trimesh(vertices=v,faces=f,process=False).export(file_type="ply")
    if mesh.exists() and mesh.read_bytes() != encoded:
        raise ValueError("Registered support changed")
    mesh.write_bytes(encoded)
    restored, faces = igl.read_triangle_mesh(str(mesh))
    if not np.array_equal(faces,f) or not np.allclose(restored,v,atol=1e-6,rtol=0):
        raise ValueError("Support export changed geometry")
    body["body_sample"] = f"clearance_{percent}"
    config, meta = dest/"measures.yaml", dest/"form.json"
    save(config, params)
    save(meta, {"segmentation":"ggg","body":body["body_sample"],"ply_sha256":digest(mesh)})
    return meta,config


def run(a):
    reg = read(a.targets/"protocol.json")
    scales = (a.percent,) if a.percent is not None else (100,80)
    schedule = [(percent,gid) for percent in scales for gid in reg["ids"]]
    if a.clearance:
        prediction = read(a.clearance)
        if prediction["body"] != digest(a.body) or prediction["labels"] != digest(a.labels):
            raise ValueError("Clearance was computed on another form")
        registered = {r["id"]:r for r in prediction["rows"]}
        schedule = []
        for gid in reg["ids"]:
            r = registered[gid]
            sid = gid.split("__")[-1]
            flat = read(a.targets/sid/"trace.json")["candidate_hems_mm"]
            if any(abs(r["flat_mm"][arm] - v) > .01 for arm,v in flat.items()):
                raise ValueError("Clearance and target cuts differ")
            taper = np.clip((r["waist_mm"]-r["hem_height_mm"])/100,0,1)
            if not taper or not r["body_section_mm"]:
                raise ValueError("Body section outside the support intervention")
            # Leave half a centimetre of room below the shorter material edge.
            reduction = max(0., 1-(flat["undo"]-5)/r["body_section_mm"])/taper
            percent = int(np.floor(100*(1-reduction)))
            if percent <= 0:
                raise ValueError("No positive scale can realize the requested clearance")
            schedule.append((percent,gid))
        if a.fixed_control:
            schedule.extend((90,gid) for gid in reg["ids"] if (90,gid) not in schedule)
    save(a.out/"protocol.json", {"source":digest(Path(__file__)), "targets":digest(a.targets/"protocol.json"),
         "body":digest(a.body),"labels":digest(a.labels),"measurements":digest(a.measurements),
         "schedule":[list(pair) for pair in schedule],"clearance":digest(a.clearance) if a.clearance else None,
         "from_worn":a.from_worn,
         "primary":"same target cut and material; round simulated hem to ten mm and choose closest flat candidate",
         "intervention":"scale horizontal coordinates below waist minus 100mm, linear transition; arms and upper body fixed"})
    rows = []
    for percent in sorted({p for p,_ in schedule}, reverse=True):
        collider, measurements = form(a,percent)
        for gid in [g for p,g in schedule if p == percent]:
            sid = gid.split("__")[-1]
            base = a.targets/sid
            setup = SimpleNamespace(config=base/"material.yaml", texture=a.texture, system_dir=a.system_dir,
                                    body_collider=collider, body_measurements=measurements, idle_card=True)
            trace = read(base/"trace.json")
            for obs in trace["observations"]:
                truth, repeat = obs["truth"], str(obs["repeat"])
                cut = base/truth/(sid+"_specification.json")
                target_record = read(base/truth/repeat/"result.json")
                original = target_record["stamp"]
                if (digest(cut),digest(setup.config),digest(a.texture)) != tuple(original[k] for k in ("source","material","texture")):
                    raise ValueError("Different cut, material or texture")
                dest = a.out/str(percent)/sid/truth/repeat
                saved = dest/"result.json"
                source = Path(target_record["drape"]["final_mesh"]) if a.from_worn else None
                if not saved.exists():
                    save(saved,compute(cut,None,dest/"simulation",setup,source_drape=source,continue_drape=a.from_worn))
                result = read(saved)
                desc = descriptor(result)
                length = None if desc is None else desc["length_mm"]
                choice = None if length is None else choose_lower({k:abs(10*round(length/10)-v) for k,v in trace["candidate_hems_mm"].items()})
                d = result.get("drape", {})
                if d and d["body_collider_sha256"] != read(collider)["ply_sha256"]:
                    raise ValueError("Simulation and form differ")
                if d and source and d["source_drape_sha256"] != digest(source):
                    raise ValueError("Different initial worn garment")
                rows.append({"percent":percent,"id":gid,"truth":truth,"repeat":repeat,"hem_mm":length,"choice":choice,
                             "joint":bool(choice==truth and obs["supplied_joint"]),
                             "clean":bool(d.get("static") and d["body_collisions"]==0 and d["self_collisions"]==0)})
    save(a.out/"summary.json",{"rows":rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("targets","body","labels","measurements","texture","system-dir","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--clearance",type=Path,help="Choose each support scale from the pre-simulation body section and shorter flat hem")
    p.add_argument("--fixed-control",action="store_true",help="Also simulate a fixed 90 percent form with adaptive selection")
    p.add_argument("--from-worn",action="store_true",help="Place the already assembled target on the diagnostic form with its native material correspondence")
    p.add_argument("--percent",type=int,choices=range(1,101),help="Run a single frozen diagnostic support")
    args = p.parse_args()
    if args.percent is not None and (args.clearance or args.fixed_control):
        p.error("Single-percent and adaptive registration are separate study modes")
    run(args)
