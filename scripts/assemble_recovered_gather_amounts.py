"""Trace a measured fullness or a compact original record through repair and 3D editing."""

import argparse
import hashlib
import json
from copy import deepcopy
from functools import cache
from pathlib import Path

import igl
import numpy as np
from audit_frozen_native_side_intents import SIDES, samples
from audit_published_hem_body_contacts import inspect, native_avatar
from compare_unilateral_assembly_to_release import assess
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative


def prepare(a):
    archived = read(a.archive / "protocol.json")
    rank = archived["rank"]
    edits = read(a.edits / "protocol.json")
    a.config = a.archive / "release_config.yaml"
    a.resolution = load_yaml(a.config)["sim"]["config"]["resolution_scale"]
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    checks = {
        "edits": a.edits / "protocol.json",
        "avatar": a.avatar / "protocol.json",
        "body": a.body,
        "texture": a.texture,
        "solver": sim,
        "settings": a.config,
        "routes": a.archive / "routes.csv",
    }
    if any(archived[k] != digest(p) for k, p in checks.items()):
        raise ValueError("Changed original assembly protocol")
    if archived["body"] != digest(
        a.system
        / read(a.system / "system.json")["bodies_default_path"]
        / "mean_all.obj"
    ):
        raise ValueError("Different collision body")
    original, records = samples(a.clean)
    if edits["adapter_sha256"] != original["adapter_sha256"]:
        raise ValueError("Different frozen inputs")
    gid = list(records)[rank - 1]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    changed = SIDES[archived["source"].index("1")]
    case = edits["cases"][f"r{rank:03}_{changed}"]
    cfg = folder / (sid + "_design_params.yaml")
    source = folder / (sid + "_specification.json")
    if digest(cfg) != case["design_digest"] or digest(source) != case["source_digest"]:
        raise ValueError("Different source or template")
    design = load_yaml(cfg)["design"]
    leaves = [
        section["sleeve"]["connect_ruffle"] for section in (design["left"], design)
    ]
    highs = [leaf["range"][1] for leaf in leaves]
    for leaf in leaves:
        leaf["v"] = 1.0
    incoming = read(a.edits / f"r{rank:03}_{changed}.json")

    @cache
    def draft(qs):
        d = deepcopy(design)
        for section, q in zip((d["left"], d), qs, strict=True):
            section["sleeve"]["connect_ruffle"]["v"] = float(q)
        return draft_design(gid, folder, d)

    actions = {r["method"]: r for r in table(a.estimates) if int(r["rank"]) == rank}
    (packet,) = [
        r
        for r in table(a.packets)
        if int(r["rank"]) == rank
        and r["damage"] == changed
        and r["method"] == "source_model"
        and r["amount_bits"] == "8"
    ]
    if packet["matched_execution"] != "1":
        raise ValueError("Pre-damage packet did not decode to a registered action")
    actions["archived_9bit"] = dict(
        packet, selected=SIDES[packet["selected"].index("1")]
    )
    references = {r["step"]: r["reference"] for r in table(a.archive / "routes.csv")}
    cuts = a.out / "cuts"
    cuts.mkdir(parents=True, exist_ok=True)
    config_link = a.out / "release_config.yaml"
    if not config_link.exists():
        config_link.symlink_to(a.config.resolve())
    if digest(config_link) != archived["settings"]:
        raise ValueError("Changed replay configuration")

    def link_original(key):
        directory = cuts / key
        old = a.archive / "cuts" / key
        if not directory.exists():
            directory.symlink_to(old.resolve(), target_is_directory=True)
        if directory.resolve() != old.resolve():
            raise ValueError("Unexpected cut reference")
        return directory

    targets = {
        step: read(link_original(key) / source.name) for step, key in references.items()
    }
    rows = []
    for method in ("draped_panels", "archived_9bit", "received_plain"):
        action = actions[method]
        fixed = edited = incoming
        if action["selected"]:
            idx = SIDES.index(action["selected"])
            q = float(action["q"])
            qs = tuple(q if i == idx else 1.0 for i in range(2))
            after = tuple(
                min(highs[i], v + 0.05) if i == idx else v for i, v in enumerate(qs)
            )
            fixed = relative(incoming, draft((1.0, 1.0)), draft(qs))
            edited = relative(fixed, draft(qs), draft(after))
        for step, doc in (("repair", fixed), ("edit", edited)):
            grade = metric(doc, targets[step])
            if (
                int(action[step]) != grade["full"]
                or abs(float(action[step + "_mm"]) - grade["sleeve_mm"]) > 1e-6
            ):
                raise ValueError("Different flat action or edit target")
            d = deepcopy(doc)
            d["pattern"]["panel_order"] = [
                x for x in d["pattern"]["panel_order"] if x is not None
            ]
            d.setdefault("parameters", {})
            d.setdefault("parameter_order", [])
            key = hashlib.sha256(
                json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            directory = cuts / key
            if (a.archive / "cuts" / key).is_dir():
                link_original(key)
                if read(directory / source.name) != d:
                    raise ValueError("Different archived cut")
            else:
                directory.mkdir(exist_ok=True)
                record_json(directory / source.name, d)
            rows.append(
                {
                    "rank": rank,
                    "method": method,
                    "changed": changed,
                    "step": step,
                    "paper_pass": grade["full"],
                    "paper_mm": grade["sleeve_mm"],
                    "cut": key,
                    "reference": references[step],
                }
            )
    atomic_table(a.out / "routes.csv", rows)
    record_json(
        a.out / "protocol.json",
        {
            "rank": rank,
            "avatar": archived["avatar"],
            "edits": archived["edits"],
            "routes": digest(a.out / "routes.csv"),
            "archive": digest(a.archive / "protocol.json"),
            "estimates": digest(a.estimates),
            "packets": digest(a.packets),
            "implementation": digest(Path(__file__)),
        },
    )
    return rows, source.name, sim


def run(a):
    rows, filename, sim = prepare(a)
    if a.prepare_only:
        return
    collider = native_avatar(a.body)
    grades, tracks = {}, {}
    results = []
    for row in rows:
        for key in (row["reference"], row["cut"]):
            if key in grades:
                continue
            p = a.out / "cuts" / key
            if (p / "0/failure.json").is_file():
                cap, quality = None, None
            else:
                cap, quality = curves(p / filename, 0, a, sim, p.is_symlink())
            g = dict(
                cut=key,
                completed=int(cap is not None),
                valid=0,
                cloth_pairs=None,
                avatar_pairs=None,
                inside_vertices=None,
            )
            if cap is not None:
                mesh = Path(read(p / "0/drape.json")["final_mesh"])
                v, f = igl.read_triangle_mesh(str(mesh))
                labels = (
                    mesh.with_name(mesh.stem + "_segmentation.txt")
                    .read_text()
                    .splitlines()
                )
                contact, _ = inspect(v, f, labels, *collider)
                cloth = intersections(v, f)["triangle_pairs"]
                g.update(
                    cloth_pairs=cloth,
                    avatar_pairs=contact["avatar_pairs"],
                    inside_vertices=contact["inside_vertices"],
                    valid=int(
                        clean(quality)
                        and cloth == 0
                        and contact["avatar_pairs"] == contact["inside_vertices"] == 0
                    ),
                )
            grades[key], tracks[key] = g, cap
            atomic_table(a.out / "assemblies.csv", list(grades.values()))
        ref, cut = row["reference"], row["cut"]
        valid = int(grades[ref]["valid"] and grades[cut]["valid"])
        g = dict(
            **row,
            valid_reference=grades[ref]["valid"],
            valid_candidate=grades[cut]["valid"],
            valid_pair=valid,
        )
        for side in SIDES:
            names = [side + "_sleeve_" + half for half in ("f", "b")]
            g[side + "_cap_mm"] = (
                float(
                    np.mean(
                        [curve_distance(tracks[cut][n], tracks[ref][n]) for n in names]
                    )
                )
                if valid
                else None
            )
        results.append(g)
        atomic_table(a.out / "scores.csv", results)
        assess(argparse.Namespace(**vars(a), assembly=a.out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "clean",
        "dataset",
        "edits",
        "surfaces",
        "avatar",
        "archive",
        "estimates",
        "packets",
        "body",
        "texture",
        "system",
        "out",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
