"""Disambiguate one frozen skirt cut with native plain and gathered drapes."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import yaml

from compare_drape_surfaces import read_surface
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from run_paired_drape import compute
from sewable.core.pattern import load_garmentcode
from test_skirt_boundary_evidence import boundary_loops, change_width, grade, interfaces, open_length


def topology(pattern):
    return sorted(tuple(sorted((s.a, s.b))) for s in pattern.stitches)


def run_case(args, gid):
    folder = args.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    dest = args.out / sid
    dest.mkdir(parents=True, exist_ok=True)
    leaf = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())["design"]["skirt"]["ruffle"]
    gather = args.gather_ratio
    if not (leaf["range"][0] <= 1. and gather*1.1 <= leaf["range"][1]):
        return {"failure": "native parameter range"}

    def native(ratio):
        return native_spec(gid, folder, None, skirt_multiplier=ratio / leaf["v"])

    filename = sid + "_specification.json"
    incoming_path = dest / filename
    incoming = registered_spec(incoming_path, native(gather), create=True)
    cut = load_garmentcode(incoming)
    links = interfaces(cut)
    plain_spec = native(1.)
    plain = load_garmentcode(plain_spec)
    widened = native_edges(plain_spec, change_width(plain, links, gather))[0]
    overlap = grade(widened, cut, links, canonical=True)
    result = {"incoming_sha256": digest(incoming_path), "overlap": overlap,
              "same_stitches": topology(plain) == topology(cut), "observations": []}
    if not (result["same_stitches"] and overlap["pass"]):
        return dict(result, failure="alternative history does not reproduce flat paper")
    cuts = {"keep": incoming, "undo": native_edges(incoming, change_width(cut, links, 1/gather))[0]}
    hems = {k: open_length(load_garmentcode(v), skirts_only=True) for k, v in cuts.items()}
    result["candidate_hems_mm"] = hems
    cfg = yaml.safe_load(args.config.read_text())
    published = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")
    cfg["sim"]["config"]["material"]["garment_edge_ke"] = published["material"]["garment_edge_ke"]
    if cfg["sim"]["config"] != published:
        raise ValueError("Mismatch with release solver settings")
    material = dest / "material.yaml"
    save(material, cfg)
    setup = SimpleNamespace(config=material, texture=args.texture, system_dir=args.system_dir,
                            body_measurements=folder/(sid+"_body_measurements.yaml"), idle_card=True)
    for truth, ratio in (("keep", gather), ("undo", 1.)):
        target_dir = dest / truth
        target_dir.mkdir(exist_ok=True)
        path = target_dir / filename
        target = load_garmentcode(registered_spec(path, native(ratio), create=True))
        target_edit = load_garmentcode(native(ratio*1.1))
        scores = {}
        for decision, spec in cuts.items():
            shape = load_garmentcode(spec)
            edit = native_edges(spec, change_width(shape, links, 1.1))[0]
            scores[decision] = {"repair": grade(spec, target, links, canonical=True),
                                "edit": grade(edit, target_edit, links, canonical=True)}
        for repeat in range(2):
            trial = target_dir / str(repeat)
            stamp = {"source": digest(path), "material": digest(material), "texture": digest(args.texture)}
            row = {"truth": truth, "repeat": repeat, "choice": None, "joint": False, "cad": scores,
                   "supplied_joint": all(v["pass"] for v in scores[truth].values())}
            result["observations"].append(row)
            record = trial / "result.json"
            if args.reuse_simulations:
                previous = args.reuse_simulations / sid / truth / str(repeat) / "result.json"
                if previous.is_file() and read(previous)["stamp"] == stamp:
                    record = previous
            if not record.exists():
                save(record, dict(stamp=stamp, **compute(path, None, trial, setup)))
            sim = read(record)
            if sim["stamp"] != stamp:
                raise ValueError("Saved run used different inputs")
            if sim.get("failure"):
                row["failure"] = sim["failure"]
                continue
            drape = sim["drape"]
            loops = boundary_loops(read_surface(Path(drape["final_mesh"]), 10))
            row["static"] = drape["static"]
            row["collisions"] = [drape["body_collisions"], drape["self_collisions"]]
            if not loops or not loops[0]["simple"]:
                row["failure"] = "no simple lowest boundary"
                continue
            observed = row["hem_mm"] = loops[0]["length_mm"]
            distances = {k: abs(v-observed) for k, v in hems.items()}
            decision = min(distances, key=distances.get) if distances["keep"] != distances["undo"] else None
            row.update(choice=decision, joint=decision == truth and row["supplied_joint"])
        save(target_dir / "trace.json", {"truth": truth, "observations": result["observations"][-2:]})
    save(dest / "trace.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "registration", "out", "config", "texture", "system-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--offset", type=int, default=0, help="Skip this many previously registered designs")
    parser.add_argument("--gather-ratio", type=float, default=1.2)
    parser.add_argument("--reuse-simulations", type=Path, help="Reuse solver results only when registered input hashes match")
    args = parser.parse_args()
    if not 1. < args.gather_ratio < float("inf"):
        parser.error("Gather ratio must be finite and above one")
    if args.offset < 0:
        parser.error("Offset must be nonnegative")
    ids = read(args.registration)["ids"][args.offset:args.offset + args.count]
    if len(ids) != args.count or not ids:
        parser.error("Insufficient registered designs")
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = {"registration": digest(args.registration), "source": digest(Path(__file__)), "ids": ids,
                "gather_ratio": args.gather_ratio,
                "conditions": "identical native gathered cut; true plain or gathered surface; two native repeats each",
                "primary": "lowest hem identifies action, repair and +10% edit pass 3mm flat grade and joins",
                "flat_alone": "either fixed action can identify exactly one of two balanced histories"}
    saved = args.out / "protocol.json"
    if saved.exists() and read(saved) != protocol:
        raise ValueError("Output contains a different registration")
    save(saved, protocol)
    results = {}
    for gid in ids:
        results[gid] = run_case(args, gid)
    save(args.out / "summary.json", results)
