"""Cold-start the selected rectangle repairs on their released default avatar."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from assemble_routed_seam_memory import assemble, distances, read_surface
from native_routing_edits import apply_moves, test_receipt
from prepare_paired_replication import write_inputs
from prepare_recovered_drapes import record_json
from project_marked_rectangle import project_panels
from run_paired_drape import compute
from score_released_routed_seams import curve_distance
from test_frozen_seam_memory import sha
from test_seams_after_coordinate_repair import assess, manifests
from trace_draped_seams import extract_curves
from sewable.gen.schema import text_to_pattern


def case(args, pos, rid, cr, dr, pred):
    folder = args.out / str(pos)
    folder.mkdir(exist_ok=True)
    batch, avatar, sid = rid.split(":")[0].split("__")
    if avatar != "default_body":
        raise ValueError("Expected released default avatar")
    data = args.data / batch / avatar / sid
    spec = data / (sid + "_specification.json")
    release = data / (sid + "_sim.ply")
    args.config = data.parent / ("dataset_properties_" + avatar + ".yaml")
    native = json.loads(spec.read_text())
    assembly = json.loads((args.study / f"case_{pos}.json").read_text())
    if sha(spec) != assembly["original_sha"]:
        raise ValueError("Native source changed")
    keys = {int(k) for k in assembly["stitches"]}
    scale = yaml.safe_load(args.config.read_text())["sim"]["config"]["resolution_scale"]
    pristine = assemble(spec, scale)
    box = read_surface(data / (sid + "_boxmesh.ply"), 10.0)
    first, four = {}, {}
    assess(cr, dr, pred, collect=first)
    assess(cr, dr, pred, editor=project_panels, collect=four)
    raw = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
    receipt = test_receipt(native, cr, dr, replay_harvest=True, all_curves=True)
    files = {"native": spec, "repeat": spec}
    for arm, cut in (
        ("raw", None),
        ("single", first["v2"]),
        ("four", four["v2"]),
        ("equal", four["equal"]),
        ("shape", four["shape"]),
    ):
        path = folder / "specs" / arm / spec.name
        path.parent.mkdir(exist_ok=True, parents=True)
        obj = receipt if cut is None else apply_moves(receipt, raw, cut)[0]
        write_inputs(path, json.dumps(obj).encode())
        files[arm] = path
    curves, rows, cached = {}, [], {}
    for arm, path in files.items():
        checksum = sha(path)
        if checksum in cached and arm != "repeat":
            result = cached[checksum]
        else:
            if arm not in ("native", "repeat"):
                seen = distances(assemble(path, scale), box, pristine[1], keys)
                prior = assembly["results"][arm]
                expect = prior["curves"]
                if (
                    set(map(int, expect)) != set(seen["curves"])
                    or any(
                        abs(seen["curves"][int(k)] - v) > 1e-5
                        for k, v in expect.items()
                    )
                    or abs(seen["release_surface_mm"] - prior["release_surface_mm"])
                    > 1e-5
                ):
                    raise ValueError(
                        "Cold-start cut does not reproduce the earlier assembly"
                    )
            dest = folder / arm
            dest.mkdir(exist_ok=True)
            record_json(
                dest / "inputs.json",
                dict(spec=checksum, config=sha(args.config), release=sha(release)),
            )
            result = compute(path, release, dest, args)
            record_json(dest / "result.json", result)
            cached[checksum] = result
        drape = result.get("drape", {})
        lines = extract_curves(Path(drape["final_mesh"]).parent, sid) if drape else {}
        curves[arm] = lines
        scored = result.get("distance", {})
        surface = (
            np.mean(
                [
                    scored[t]["mean_mm"]
                    for t in ("candidate_to_reference", "reference_to_candidate")
                ]
            )
            if scored
            else ""
        )
        for k in sorted(keys):
            ok = k in lines and k in curves["native"]
            rows.append(
                dict(
                    position=pos,
                    arm=arm,
                    join=sorted(keys).index(k) + 1,
                    curve_mm=curve_distance(lines[k], curves["native"][k])
                    if ok
                    else "",
                    surface_mm=surface,
                    static=drape.get("static", ""),
                    body_contacts=drape.get("body_collisions", ""),
                    self_contacts=drape.get("self_collisions", ""),
                    failure=result.get("failure", ""),
                )
            )
    return rows


def run(args):
    regs = json.loads((args.study / "protocol.json").read_text())
    chosen = {k: rid for k, rid, _ in regs["cases"] if k in (7, 10)}
    ids, preds, paths = manifests(args.root, None, "broad")
    if len(chosen) != 2 or regs["pred_sha256"] != sha(args.root / "pert/raw.jsonl"):
        raise ValueError("Expected the two observed 2D repair cases")
    args.out.mkdir(exist_ok=True, parents=True)
    record_json(
        args.out / "protocol.json",
        dict(
            positions=sorted(chosen),
            assembly=sha(args.study / "aggregate.csv"),
            system=sha(args.system_dir / "system.json"),
            texture=sha(args.texture),
            script=sha(Path(__file__)),
        ),
    )
    with paths[0].open() as clean, paths[1].open() as damaged:
        rows = []
        for pos, (rid, pred) in enumerate(zip(ids, preds, strict=True), 1):
            cr, dr = json.loads(next(clean)), json.loads(next(damaged))
            if pos in chosen:
                if not chosen[pos] == rid == cr["id"] == dr["id"]:
                    raise ValueError("Different garment")
                rows.extend(case(args, pos, rid, cr, dr, pred))
            if pos == max(chosen):
                break
    with (args.out / "aggregate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "study", "data", "system_dir", "texture", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
