"""Follow a jointly missed gather on a contact-clean input through independent cold assemblies."""

import argparse
from copy import deepcopy
from functools import cache
import hashlib
import json
from pathlib import Path

import igl
import numpy as np
import yaml
from audit_published_hem_body_contacts import inspect, native_avatar
from diagnose_native_gather_drape import simulation_settings
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from query_mixed_export_disagreements import as_pair, edited_pair
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_unilateral_hidden_gather_amount import observed


def store(folder, sid, doc):
    normalized = deepcopy(doc)
    pattern = normalized["pattern"]
    order = [n for n in pattern["panel_order"] if n is not None]
    if len(set(order)) != len(order) or set(order) != set(pattern["panels"]):
        raise ValueError("Invalid cut order")
    pattern["panel_order"] = order
    normalized.setdefault("parameters", {})
    normalized.setdefault("parameter_order", [])
    key = hashlib.sha256(
        json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path = folder / "cuts" / key / (sid + "_specification.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    record_json(path, normalized)
    return path


def run(a):
    plan = a.cohort / "protocol.json"
    rowsets = [a.queries, a.geometry, a.contacts]
    if any(read(p / "protocol.json")["cohort"] != digest(plan) for p in rowsets):
        raise ValueError("Unmatched digital studies")
    queries = {
        (int(r["rank"]), r["method"]): r
        for r in table(a.queries / "scores.csv")
        if r["arm"] == "plain"
    }
    eligible = [
        int(r["rank"])
        for r in table(a.contacts / "scores.csv")
        if r["valid"] == "1"
        and queries[int(r["rank"]), "head_edit_disagreement"]["query"] == "0"
        and queries[int(r["rank"]), "head_edit_disagreement"]["joint"] == "0"
    ]
    if not eligible:
        raise ValueError("No eligible failure")
    n = min(eligible)
    item = read(plan)["roster"][n - 1]
    sample = a.data.joinpath(*item["gid"].split("__"))
    a.out.mkdir(parents=True, exist_ok=True)
    archived = read(a.reference / "protocol.json")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    cfg = load_yaml(a.reference / "release_config.yaml")
    if (
        archived["settings"] != digest(a.reference / "release_config.yaml")
        or archived["solver"] != digest(sim)
        or archived["texture"] != digest(a.texture)
        or archived["body"] != digest(a.body)
        or digest(
            a.system
            / read(a.system / "system.json")["bodies_default_path"]
            / "mean_all.obj"
        )
        != digest(a.body)
    ):
        raise ValueError("Simulator, native body or texture changed")
    cfg["sim"]["config"] = simulation_settings(
        sample.parent / "dataset_properties_default_body.yaml"
    )
    a.config = a.out / "release_config.yaml"
    if not a.config.exists():
        with a.config.open("x") as out:
            yaml.safe_dump(cfg, out)
    if load_yaml(a.config) != cfg:
        raise ValueError("Changed released simulation settings")
    a.resolution = cfg["sim"]["config"]["resolution_scale"]
    acts = prepare_actions(a.data, item, (1.0, 1.0))
    (graph,) = [
        r
        for r in table(a.geometry / "scores.csv")
        if int(r["rank"]) == n
        and r["arm"] == "plain"
        and r["method"] == "component_graph_mesh"
    ]
    ratios, flags = observed(acts.source, fine=True)
    packet = pack_sleeves("".join(str(int(f)) for f in flags), ratios, acts.bounds)
    truth = (acts.source, acts.target)
    refs = [store(a.out, sample.name, t) for t in truth]
    routes = []
    for method, packed, expected in (
        ("geometry", as_pair(graph), graph),
        ("record", unpack_sleeves(packet, acts.bounds), queries[n, "always"]),
    ):
        if method == "record" and len(packet) != int(expected["bytes"]):
            raise ValueError("Different source record")
        for stage, doc, target, ref in zip(
            ("repair", "edit"), edited_pair(acts, packed), truth, refs, strict=True
        ):
            g = metric(doc, target)
            if (
                g["full"] != int(expected[stage])
                or abs(g["sleeve_mm"] - float(expected[stage + "_mm"])) > 1e-7
            ):
                raise ValueError("Native result no longer matches frozen evaluation")
            cut = store(a.out, sample.name, doc)
            routes.append(
                dict(
                    rank=n,
                    method=method,
                    stage=stage,
                    source_mask=item["mask"],
                    paper_pass=g["full"],
                    paper_mm=g["sleeve_mm"],
                    cut=cut.parent.name,
                    reference=ref.parent.name,
                )
            )
    atomic_table(a.out / "routes.csv", routes)
    record_json(
        a.out / "protocol.json",
        dict(
            rank=n,
            eligible=eligible,
            cohort=digest(plan),
            inputs=[digest(p / "scores.csv") for p in rowsets],
            cut_routes=digest(a.out / "routes.csv"),
            reference=digest(a.reference / "protocol.json"),
            settings=digest(a.config),
            source_bytes=len(packet),
            script=digest(Path(__file__)),
        ),
    )
    if a.prepare_only:
        return
    body = native_avatar(a.body)
    quality_rows = []

    @cache
    def simulate(key):
        path = a.out / "cuts" / key / (sample.name + "_specification.json")
        track, quality = curves(path, 0, a, sim, False)
        row = dict(
            cut=key,
            completed=int(track is not None),
            valid=0,
            cloth_pairs=None,
            avatar_pairs=None,
            inside_vertices=None,
        )
        if track is not None:
            mesh = Path(read(path.parent / "0/drape.json")["final_mesh"])
            v, f = igl.read_triangle_mesh(str(mesh))
            labels = (
                mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
            )
            check, _ = inspect(v, f, labels, *body)
            cloth = intersections(v, f)["triangle_pairs"]
            row.update(
                cloth_pairs=cloth,
                avatar_pairs=check["avatar_pairs"],
                inside_vertices=check["inside_vertices"],
                valid=int(
                    clean(quality)
                    and cloth == check["avatar_pairs"] == check["inside_vertices"] == 0
                ),
            )
        quality_rows.append(row)
        atomic_table(a.out / "assemblies.csv", quality_rows)
        return track, row["valid"]

    result = []
    for route in sorted(routes, key=lambda r: r["stage"] != "repair"):
        ref, ref_ok = simulate(route["reference"])
        cut, cut_ok = simulate(route["cut"])
        out = dict(**route, valid_reference=ref_ok, valid_candidate=cut_ok)
        for side in ("left", "right"):
            names = [side + "_sleeve_" + h for h in ("f", "b")]
            out[side + "_cap_mm"] = (
                float(np.mean([curve_distance(cut[k], ref[k]) for k in names]))
                if ref_ok and cut_ok
                else None
            )
        result.append(out)
        atomic_table(a.out / "scores.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "data",
        "cohort",
        "geometry",
        "queries",
        "contacts",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
