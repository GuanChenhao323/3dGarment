"""Resolve keep, equalize, or remove added fullness using independent published and plain-program drapes."""

import argparse
import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import CandidateSimulationFailure, gather_candidates, run as resolve
from run_paired_drape import compute
from select_native_cap_anchor import family
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def measure(spec, target, factor):
    cut = load_garmentcode(spec)
    caps = list(cap_edges(canonical(target)).values())
    keys = {frozenset(k) for k in caps}
    guards = [(s.a,s.b) for s in target.stitches if frozenset((s.a,s.b)) not in keys and
              abs(target.edge(s.a).length()-target.edge(s.b).length()) <= 3]
    error = max(abs(cut.edge(s).length()-factor*target.edge(s).length()) for s,_ in caps)
    lost = sum(abs(cut.edge(s).length()-cut.edge(t).length()) > 3 for s,t in guards)
    return {"max_cap_error_mm":error,"lost_joins":lost,"cap_and_joins":bool(error<=3 and not lost)}


def case(a,gid,study,simulate):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    source = folder/(sid+"_specification.json")
    body = folder/(sid+"_body_measurements.yaml")
    plain = study/"references"/sid/"plain"/source.name
    manifest = read(study/"references/registration.json")["cases"][gid]
    if digest(plain) != manifest["plain"]["hash"]:
        raise ValueError("Different plain-program reference")
    raw = read(source)
    native = load_garmentcode(raw)
    caps = list(cap_edges(canonical(native)).values())
    b = a.out/sid
    prior = a.extend_from/sid if a.extend_from else None
    dirty = b/"damaged"/source.name
    dirty.parent.mkdir(exist_ok=True,parents=True)
    record_json(dirty, native_edges(raw, family(native,caps,1.2,[0])[0])[0])
    inputs = {"clean":source,"damaged":dirty}
    targets = {"release":native,"plain":load_garmentcode(read(plain))}
    arm = 10*yaml.safe_load(body.read_text())["body"]["arm_length"]
    grades = {}
    for condition,path in inputs.items():
        for action,spec in gather_candidates(read(path),arm,"native",staged=bool(prior)).items():
            grades[condition+"/"+action] = {k:dict(measure(spec,t,1), boundary_mm=max_difference(load_garmentcode(spec),t))
                                             for k,t in targets.items()}
    record_json(b/"flat.json",{"id":gid,"release_spec":digest(source),"plain_spec":digest(plain),"grades":grades})
    if prior:
        old = read(prior/"flat.json")
        if (old["id"],old["release_spec"],old["plain_spec"]) != (gid,digest(source),digest(plain)) or any(
            grades[k] != v for k,v in old["grades"].items()):
            raise ValueError("Original three action patterns failed to replay")
    if not simulate:
        return
    conf = yaml.safe_load(a.config.read_text())
    release_cfg = simulation_settings(folder.parent/"dataset_properties_default_body.yaml")
    conf["sim"]["config"]["material"]["garment_edge_ke"] = release_cfg["material"]["garment_edge_ke"]
    if conf["sim"]["config"] != release_cfg:
        raise ValueError("Release differs beyond the material parameter")
    cfg = b/"material.yaml"
    if not cfg.exists():
        with cfg.open("x") as stream:
            yaml.safe_dump(conf,stream)
    if yaml.safe_load(cfg.read_text()) != conf:
        raise ValueError("Different stored material")
    base = dict(config=cfg,texture=a.texture,system_dir=a.system_dir,body_measurements=body,idle_card=True)
    rows = {}
    released = folder/(sid+"_sim.ply")
    prior_rows = read(prior/"summary.json")["rows"] if prior else {}
    for j in range(2):
        failed = {}
        ref = b/"plain_target"/str(j)
        stamp = {"spec":digest(plain),"config":digest(cfg),"repeat":j}
        if prior:
            ref = prior/"plain_target"/str(j)
        if not prior and not (ref/"result.json").exists():
            record_json(ref/"result.json",{"protocol":stamp,**compute(plain,None,ref,SimpleNamespace(**base))})
        sim = read(ref/"result.json")
        if sim["protocol"] != stamp:
            raise ValueError("Plain-program target changed")
        sources = {"release":released}
        if not sim.get("failure"):
            sources["plain"] = Path(sim["drape"]["final_mesh"])
        for target in targets:
            for condition,path in inputs.items():
                key = f"{condition}/{target}/{j}"
                truth = "repair" if target=="plain" else "keep" if condition=="clean" else "reduce"
                row = rows[key] = {"truth":truth,"correct":False}
                if prior and "failure" in prior_rows[key]:
                    row["failure"] = prior_rows[key]["failure"]
                    continue
                if target not in sources or condition in failed:
                    row["failure"] = failed.get(condition, "target simulation")
                    continue
                dest = b/"queries"/key
                with tempfile.TemporaryDirectory(dir=b) as tmp:
                    pts = Path(tmp)/"points.npy"
                    seed = int.from_bytes(hashlib.sha256((gid+"/"+target).encode()).digest()[:4],"big")
                    np.save(pts,sample_points(read_surface(sources[target],10),2000,seed))
                    # Each repeat has its own independently simulated action library.
                    args = SimpleNamespace(**base,pattern=path,points_mm=pts,work=b/"candidates"/condition/str(j),
                                           out=dest,action_set="gather-and-error",cad_precision="native",edit_factor=1.1)
                    if prior:
                        args.staged_equality = True
                        for k in ("keep","repair","reduce"):
                            archive = prior/"candidates"/condition/str(j)/k/"simulation/result.json"
                            setattr(args,k+"_simulation",archive)
                    try:
                        out = resolve(args)
                    except CandidateSimulationFailure as exc:
                        failed[condition] = row["failure"] = str(exc)
                        continue
                duplicate = any(c["mesh"]==digest(sources[target]) for c in out["candidates"].values())
                action = out["action"]
                semantic = "repair" if action == "staged" else action
                row.update(action=action,duplicate=duplicate,correct=bool(not duplicate and semantic==truth),
                           local=out["local_points"],cost_mm=out["local_cost_mm"],quality=out["quality"])
                if prior:
                    old_query = prior_rows[key]
                    restricted = sorted((cost,k) for k,cost in out["local_cost_mm"].items() if k!="staged")
                    row["original_support"] = {"points":old_query["local"],"action":old_query["action"]}
                    row["without_staged_on_common_support"] = (restricted[0][1] if len(restricted)>=2 and
                                                                restricted[0][0]<restricted[1][0] else None)
                if action is not None:
                    repaired = read(dest/"repair"/source.name)
                    row["repair"] = dict(measure(repaired,targets[target],1.),
                                         boundary_mm=max_difference(load_garmentcode(repaired),targets[target]))
                    row["edit"] = measure(read(dest/"edit"/source.name),targets[target],1.1)
    record_json(b/"summary.json",{"id":gid,"rows":rows})


def run(a):
    proto = read(a.confirmation/"protocol.json")
    ids = [proto["excluded_development"],*proto["ids"]]
    owners = {g:d for d in a.study for g in read(d/"references/registration.json")["cases"]}
    a.out.mkdir(parents=True,exist_ok=True)
    record_json(a.out/"protocol.json",{"source":digest(Path(__file__)), "resolver":digest(Path(__file__).with_name("resolve_sleeve_from_drape.py")),
                "source_cohort":digest(a.confirmation/"protocol.json"),"ids":ids,"pilot":ids[0],
                "primary":"two repeats of both target surfaces on both incoming cuts, all eight choices correct",
                "cad":"repair and +10% edit sleeve lengths within 3mm, no previously matched noncap joins lost",
                "target":"independent released gather and matched-material simulation of separately redrafted plain program",
                "missing_or_identical":"failed comparison",
                "reuse":digest(a.extend_from/"protocol.json") if a.extend_from else None})
    for gid in ids:
        case(a,gid,owners[gid],False)
    if not a.flat_only:
        for gid in (ids if a.all else ids[:1]):
            case(a,gid,owners[gid],True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("confirmation","dataset","config","texture","system-dir","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--study",type=Path,action="append",required=True)
    p.add_argument("--flat-only",action="store_true")
    p.add_argument("--all",action="store_true")
    p.add_argument("--extend-from",type=Path,help="Reuse the three-arm matched simulations and add staged equality.")
    run(p.parse_args())
