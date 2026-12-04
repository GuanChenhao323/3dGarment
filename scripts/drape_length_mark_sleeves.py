"""Compare same-length sleeve repairs on a native body and against an independently released drape."""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from diagnose_native_gather_drape import simulation_settings
from drape_adaptive_sleeve_handoff import curves
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from scipy.spatial import cKDTree
from score_released_routed_seams import curve_distance
from sleeve_curve_witness import encode
from test_length_mark_sleeve_ambiguity import alternative
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save
from test_sleeve_curve_witness import front_caps, recover, set_caps
from test_visible_cap_scan import distances

from sewable.core.pattern import load_garmentcode


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def clean(quality):
    return bool(
        quality
        and quality["static"]
        and quality["self_collisions"] == 0
        and quality["body_collisions"] == 0
    )


def run(a):
    study = a.roster / "registration.json"
    reg = read(study)
    pairs = table(a.pairs / "scores24.csv")
    if read(a.pairs / "protocol.json")["registry"] != digest(study):
        raise ValueError("Different sleeve roster")
    matched = {
        int(r["rank"])
        for r in table(a.source_scores)
        if r["history"] == "gather"
        and r["method"] == "external_intact"
        and r["edit_policy"] == "fraction"
        and r["source_match"] == "1"
    }
    eligible = [
        int(r["rank"])
        for r in pairs
        if r["history"] == "gather"
        and int(r["rank"]) in matched
        and r["status"] == "paired"
        and r["equal_archived_words"] == "1"
        and r["simple_sampled_outlines"] == "1"
        and float(r["source_separation_low_mm"]) > 6
    ]
    selection = "first gathered rank with matched released original and simple sampled separated length/mark pair"
    if a.require_clean_reference:
        from inspect_matched_cap_drape_contacts import release_surface

        a.out.mkdir(parents=True, exist_ok=True)
        audited = []
        for candidate in sorted(eligible):
            entry = reg["cases"][candidate - 1]
            source = a.dataset.joinpath(*entry["gid"].split("__"))
            audited.append(
                {
                    "rank": candidate,
                    **release_surface(source, source / (source.name + "_sim.ply")),
                }
            )
        clean_ranks = [
            r["rank"] for r in audited if r["release"]["triangle_pairs"] == 0
        ]
        record_json(
            a.out / "reference_screen.json",
            {
                "registry": digest(study),
                "pair_scores": digest(a.pairs / "scores24.csv"),
                "source_scores": digest(a.source_scores),
                "eligible": sorted(eligible),
                "rows": audited,
                "clean": clean_ranks,
            },
        )
        if len(clean_ranks) < a.clean_order:
            return
        rank = sorted(clean_ranks)[a.clean_order - 1]
        if a.clean_order > 1:
            selection = f"Eligible collision-free release number {a.clean_order} in increasing frozen roster rank"
        selection += (
            " and zero independent triangle intersections on the published reference"
        )
    else:
        rank = min(eligible)
    c = reg["cases"][rank - 1]
    folder = a.dataset.joinpath(*c["gid"].split("__"))
    sid = folder.name
    raw = folder / (sid + "_specification.json")
    src = a.source / f"gather{rank}" / "intact.json"
    manifest = read(a.source / "input_manifest.json")
    item = next(
        x
        for x in manifest["rows"]
        if (x["history"], x["rank"], x["mode"]) == ("gather", rank, "intact")
    )
    if (
        manifest["registry"] != digest(study)
        or digest(src) != item["source_sha256"]
        or digest(raw) != c["spec"]
    ):
        raise ValueError("Input reference changed")
    original = read(src)
    # GCD-MM pads its model-facing panel order with null slots.
    pattern = original["pattern"]
    order = [name for name in pattern["panel_order"] if name is not None]
    if len(order) != len(pattern["panels"]) or set(order) != set(pattern["panels"]):
        raise ValueError("Panel order must enumerate the entire pattern exactly once")
    pattern["panel_order"] = order
    original.setdefault("parameters", {})
    original.setdefault("parameter_order", [])
    pat = load_garmentcode(original)
    if not score(read(raw), pat)["full"]:
        raise ValueError("Selected original does not match the released reference")
    mes = folder / (sid + "_body_measurements.yaml")
    body = load_yaml(mes)["body"]
    template = a.system / Path(read(a.system / "system.json")["bodies_default_path"])
    standard = load_yaml(template / "mean_all.yaml")["body"]
    if any(
        body[k] != standard[k]
        for k in ("height", "waist", "arm_length", "arm_pose_angle", "wrist")
    ):
        raise ValueError("Collider does not match")
    arm = 10 * body["arm_length"]
    roles = front_caps(pat, arm)
    coords = {s: f.coordinates(pat.edge(ref)) for s, (ref, f) in roles.items()}
    other = {s: alternative(v, roles[s][1].chord) for s, v in coords.items()}
    receipt = set_caps(
        original, pat, roles, {s: (v + other[s]) / 2 for s, v in coords.items()}
    )
    cuts = {
        "source": original,
        "alternative": set_caps(original, pat, roles, other),
        "common_receipt": receipt,
    }
    for name, targets in (("source", coords), ("alternative", other)):
        packets = {
            s: encode("two_marks", v, roles[s][1].chord) for s, v in targets.items()
        }
        cuts["restored_" + name] = recover(receipt, arm, "two_marks", packets)
    a.out.mkdir(exist_ok=True, parents=True)
    paths = {}
    for label, doc in cuts.items():
        path = a.out / label / (sid + "_specification.json")
        path.parent.mkdir(exist_ok=True)
        record_json(path, doc)
        paths[label] = path
    cfg = load_yaml(a.config)
    cfg["sim"]["config"] = simulation_settings(
        folder.parent / "dataset_properties_default_body.yaml"
    )
    a.config = a.out / "release_config.yaml"
    if not a.config.exists():
        with a.config.open("x") as f:
            yaml.safe_dump(cfg, f)
    if load_yaml(a.config) != cfg:
        raise ValueError("Simulation config changed")
    a.resolution = cfg["sim"]["config"]["resolution_scale"]
    released = folder / (sid + "_sim.ply")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    record_json(
        a.out / "protocol.json",
        {
            "rank": rank,
            "selection": selection,
            "eligible": sorted(eligible),
            "registry": digest(study),
            "script": digest(Path(__file__)),
            "simulator": digest(sim),
            "body": digest(template / "mean_all.obj"),
            "body_measurements": digest(mes),
            "config": digest(a.config),
            "reference_surface": digest(released),
            "cuts": {k: digest(v) for k, v in paths.items()},
            "evaluation": "two separate cold starts; report rest/no-contact quality, both front-cap distances to the opposite-start references, and released surface distance in a shared cap neighborhood",
        },
    )
    if a.prepare_only:
        return
    states = {}
    points = sample_points(read_surface(released, 10), 4000, 173)
    for start in (0, 1):
        for label, path in paths.items():
            track, quality = curves(path, start, a, sim, False)
            dest = path.parent / str(start)
            curve = (
                None
                if track is None
                else {k: track[k] for k in ("right_sleeve_f", "left_sleeve_f")}
            )
            surface = (
                None
                if curve is None
                else distances(
                    points,
                    read_surface(Path(read(dest / "drape.json")["final_mesh"]), 10),
                )
            )
            states[label, start] = (curve, quality, surface)
    anchors = [
        q
        for s in (0, 1)
        for name in ("source", "alternative")
        if states[name, s][0]
        for q in states[name, s][0].values()
    ]
    local = (
        cKDTree(np.vstack(anchors)).query(points)[0] <= 50
        if anchors
        else np.zeros(len(points), dtype=bool)
    )
    rows = []
    for (label, start), (curve, quality, surface) in states.items():
        row = {
            "method": label,
            "start": start,
            "clean": int(clean(quality)),
            "quality_available": int(quality is not None),
            "release_local_points": int(local.sum()),
            "release_global_mm": float(surface.mean()) if surface is not None else None,
            "release_local_mm": float(surface[local].mean())
            if surface is not None and local.any()
            else None,
        }
        if quality:
            row.update(quality)
        for target in ("source", "alternative"):
            other_curve, other_quality, _ = states[target, 1 - start]
            row[target + "_valid"] = int(clean(quality) and clean(other_quality))
            row[target + "_cap_mm"] = (
                float(
                    np.mean(
                        [curve_distance(v, other_curve[k]) for k, v in curve.items()]
                    )
                )
                if curve and other_curve
                else None
            )
        rows.append(row)
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "dataset",
        "roster",
        "source",
        "pairs",
        "source_scores",
        "system",
        "config",
        "texture",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--require-clean-reference", action="store_true")
    p.add_argument("--clean-order", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    if args.clean_order != 1 and not args.require_clean_reference:
        p.error("--clean-order requires --require-clean-reference")
    run(args)
