"""Compare actual selected native cuts and their subsequent edits to paired program redrafts."""

import argparse
import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from edit_matched_cap_intents import read
from compare_drape_surfaces import read_surface, sample_points
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from replay_native_gather_edits import topology
from resolve_sleeve_from_drape import run as resolve
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure


def peak(displacement):
    return float(np.linalg.norm(displacement, axis=1).max())


def replay_construction(folder, source, gid, summary, prior, dest, preserve, opening_mode, segment_order):
    sid = gid.split("__")[-1]
    for key,row in summary["rows"].items():
        if not row.get("action") or row.get("duplicate"):
            continue
        condition,target,repeat = key.split("/")
        history = prior/sid
        work = folder/"candidates"/condition/repeat
        mesh = (source/(sid+"_sim.ply") if target=="release" else
                Path(read(history/"plain_target"/repeat/"result.json")["drape"]["final_mesh"]))
        pattern = (source if condition=="clean" else folder/"damaged")/(sid+"_specification.json")
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            points = Path(tmp)/"points.npy"
            seed = int.from_bytes(hashlib.sha256((gid+"/"+target).encode()).digest()[:4],"big")
            np.save(points,sample_points(read_surface(mesh,10),2000,seed))
            args = SimpleNamespace(pattern=pattern, body_measurements=source/(sid+"_body_measurements.yaml"),
                                   points_mm=points,work=work,out=dest/"queries"/key,edit_factor=1.1,
                                   staged_equality=True,construction_editor=True,action_set="gather-and-error")
            args.preserve_admissible = preserve
            args.whole_opening = opening_mode
            args.segment_order = segment_order
            for k in ("keep","reduce","repair","staged"):
                lib = folder if k=="staged" else history
                setattr(args,k+"_simulation",lib/"candidates"/condition/repeat/k/"simulation/result.json")
            decision = resolve(args)
        old = read(folder/"queries"/key/"decision.json")
        if any(decision[k]!=old[k] for k in ("action","points","candidates","local_cost_mm")):
            raise ValueError("The construction replay changed the drape evidence or action")


def grade(folder, gid, dataset, replay_dir=None):
    sid = gid.split("__")[-1]
    source = dataset.joinpath(*gid.split("__"))
    filename = sid + "_specification.json"
    flat = read(folder / "flat.json")
    summary = read(folder / "summary.json")
    if gid != summary["id"] or gid != flat["id"] or digest(source / filename) != flat["release_spec"]:
        raise ValueError("Frozen pilot and native release differ")
    release = load_garmentcode(source / filename)
    signature = topology(release)
    targets = {}
    for name, factor in (("release", None), ("plain", 1.)):
        original, edited = [load_garmentcode(native_spec(gid, source, factor, multiplier=m)) for m in (1., 1.1)]
        if any(topology(p) != signature for p in (original, edited)):
            raise ValueError("Parameter edit changed indexed boundary or stitch topology")
        targets[name] = (release if name == "release" else original, original, edited)
    rows = {}
    for key, prior in summary["rows"].items():
        condition, target, repeat = key.split("/")
        row = rows[key] = {"correct": prior["correct"], "joint": False}
        if not prior.get("action") or prior.get("duplicate"):
            continue
        query = (replay_dir or folder) / "queries" / condition / target / repeat
        decision = read(query / "decision.json")
        if decision["action"] != prior["action"] or decision["edit_factor"] != 1.1:
            raise ValueError("Archived action or requested factor differs")
        target_repair, program_base, target_edit = targets[target]
        cuts = []
        for task, ref in (("repair", target_repair), ("edit", target_edit)):
            path = query / task / filename
            if digest(path) != decision[task + "_sha256"]:
                raise ValueError("Exported cut hash differs from the original decision")
            spec = read(path)
            cut = load_garmentcode(spec)
            if topology(cut) != signature:
                raise ValueError("Export changed indexed boundary or stitch topology")
            cuts.append(samples(cut))
            err = measure(spec, ref, 1.)
            err["max_boundary_mm"] = peak(cuts[-1] - samples(ref))
            err["pass"] = err["cap_and_joins"] and err["max_boundary_mm"] <= 3.
            row[task] = err
        expected = flat["grades"][condition + "/" + decision["action"]][target]["boundary_mm"]
        if replay_dir is None and not np.isclose(row["repair"]["max_boundary_mm"], expected, atol=1e-5, rtol=0):
            raise ValueError("Independent redraft changed the archived repair target")
        # Subtract paired motions to isolate edit behavior from any initial repair error.
        motion = (cuts[1] - cuts[0]) - (samples(target_edit) - samples(program_base))
        row.update(action=decision["action"], edit_motion_max_mm=peak(motion),
                   joint=row["correct"] and row["repair"]["pass"] and row["edit"]["pass"])
        if replay_dir:
            row["cad_action"] = decision["cad_action"]
    return {"id": gid, "pilot_summary": digest(folder / "summary.json"),
            "source_redraft_max_mm": peak(samples(targets["release"][1]) - samples(release)),
            "joint": sum(r["joint"] for r in rows.values()), "queries": len(rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "dataset", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--construction-from",type=Path,help="Replay the four-action study using its preceding three-action simulation library.")
    parser.add_argument("--preserve-admissible",action="store_true")
    parser.add_argument("--whole-opening",choices=("midpoint","floor"))
    parser.add_argument("--segment-order",action="store_true")
    parser.add_argument("--garment",help="Score another named garment in the frozen study roster.")
    args = parser.parse_args()
    if (args.preserve_admissible or args.whole_opening or args.segment_order) and not args.construction_from:
        parser.error("Construction edit options require --construction-from")
    registration = read(args.study / "protocol.json")
    gid = args.garment or registration["pilot"]
    if gid not in registration["ids"]:
        raise ValueError("Garment is outside the frozen roster")
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.study / gid.split("__")[-1]
    if args.construction_from:
        if registration["reuse"] != digest(args.construction_from/"protocol.json"):
            raise ValueError("Different three-action study")
        replay_construction(folder,args.dataset.joinpath(*gid.split("__")),gid,read(folder/"summary.json"),
                            args.construction_from,args.out,args.preserve_admissible,args.whole_opening,args.segment_order)
    result = grade(folder, gid, args.dataset,args.out if args.construction_from else None)
    record_json(args.out / "summary.json", dict(result, study=digest(args.study / "protocol.json"),
                scorer=digest(Path(__file__)), draft_source=digest(Path(__file__).with_name("estimate_cap_fullness_from_surface.py"))))
