"""Trace the same material edge through independent drapes of two native edit targets."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import yaml
from prepare_recovered_drapes import record_json
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode

ARMS = (
    "A1",
    "A2",
    "B1",
    "B2",
    "single",
    "attributed_A",
    "attributed_B",
    "length_A",
    "length_B",
)


def edge_features(flat, world):
    """Sample by flat pattern arclength. Use long 3D chords to measure extrinsic shape."""
    lengths = np.linalg.norm(np.diff(flat, axis=0), axis=1)
    if len(lengths) == 0 or np.any(lengths <= 1e-8):
        raise ValueError("Degenerate boundary sampling interval")
    arc = np.r_[0, lengths.cumsum()]
    fractions = np.linspace(0, arc[-1], 9)
    points = np.stack([np.interp(fractions, arc, coord) for coord in world.T], axis=1)
    i, j = np.triu_indices(len(points), k=4)
    chords = np.linalg.norm(points[i] - points[j], axis=1)
    return {
        "chords_mm": chords,
        "chords_per_rest_length": chords / arc[-1],
        "body_position_mm": points,
    }, {"flat_arc_mm": float(arc[-1]), "end_span_mm": float(chords[j - i == 8][0])}


def nearby_intersections(faces, crossings, boundary):
    vertices = np.asarray(boundary)
    counts = []
    for _ in range(3):
        local = np.isin(faces, vertices).any(axis=1)
        counts.append(int(np.count_nonzero(local[crossings].any(axis=1))))
        vertices = np.unique(faces[local])
    return {"global_face_pairs": len(crossings), "pairs_touching_rings_0_1_2": counts}


def extract(record, config, edges, cache, intersections):
    from pygarment.meshgen.boxmeshgen import BoxMesh

    mesh_path = Path(record["drape"]["final_mesh"])
    sid = record["protocol"]["id"].split("__")[-1]
    spec = mesh_path.with_name(sid + "_specification.json")
    digest = hashlib.sha256(spec.read_bytes()).hexdigest()
    if (digest, config[0]) != (
        record["protocol"]["spec"],
        record["protocol"]["config"],
    ):
        raise ValueError("Native simulation provenance differs")
    source = record["drape"].get("source_drape_path")
    key = digest, record["drape"].get("source_spec_sha256")
    if key not in cache:
        if source:
            from native_drape_continuation import EditedBoxMesh, signature

            original = Path(source).with_name(spec.name)
            if signature(original) != key[1]:
                raise ValueError("Continuation source geometry differs")
            mesh = EditedBoxMesh(spec, config[1], original)
        else:
            mesh = BoxMesh(str(spec), config[1])
        mesh.load()
        native = load_garmentcode(spec)
        probes = {}
        for name, idx in edges:
            panel = mesh.panels[name]
            flipped = native.panels[name].meta.get("reversed", False)
            index = len(panel.edges) - 1 - idx if flipped else idx
            local = np.asarray(panel.edges[index].vertex_range)
            if flipped:
                local = local[::-1]
            flat = 10 * np.asarray(panel.panel_vertices)[local]
            mapped = mesh._get_glob_ids(panel, local)
            probes[name, idx] = (flat, mapped)
        cache[key] = (np.asarray(mesh.vertices) * 10, np.asarray(mesh.faces), probes)
    reference, faces, probes = cache[key]
    rest, initial = read_obj(mesh_path.with_name(sid + "_boxmesh.obj"))
    final, last = read_obj(mesh_path)
    if not (
        np.array_equal(faces, initial)
        and np.array_equal(initial, last)
        and final.shape == rest.shape
        and np.allclose(reference, rest, atol=1e-6, rtol=0)
    ):
        raise ValueError("Material mesh correspondence failed")
    values = {e: edge_features(flat, final[ids]) for e, (flat, ids) in probes.items()}
    if intersections:
        from igl.copyleft.cgal import remesh_self_intersections

        _, _, crossings, _, _ = remesh_self_intersections(
            final, faces, detect_only=True
        )
        for e, (_, indices) in probes.items():
            values[e][1]["intersections"] = nearby_intersections(
                faces, crossings, indices
            )
    return values


def distance(a, b):
    diff = (a - b) ** 2
    return float(np.sqrt(np.mean(diff.sum(axis=1) if diff.ndim == 2 else diff)))


def comparison(values):
    within = [distance(values[x + "1"], values[x + "2"]) for x in "AB"]
    between = [
        distance(values["A" + a], values["B" + b]) for a, b in product("12", repeat=2)
    ]
    result = {}
    for method in ("single", "attributed", "length"):
        arms = [
            method if method == "single" else method + "_" + label for label in "AB"
        ]
        if not all(k in values for k in arms):
            continue
        margins = []
        for a, b in product("12", repeat=2):
            correct = [
                distance(values[arms[0]], values["A" + a]),
                distance(values[arms[1]], values["B" + b]),
            ]
            swapped = [
                distance(values[arms[0]], values["B" + b]),
                distance(values[arms[1]], values["A" + a]),
            ]
            margins.append(np.subtract(swapped, correct).tolist())
        result[method] = {
            "swapped_minus_correct": margins,
            "both_targets_closer_all_repeats": bool(np.min(margins) > 1e-8),
            "paired_assignment_all_repeats": bool(
                np.min(np.mean(margins, axis=1)) > 1e-8
            ),
        }
    return {
        "within": within,
        "between": between,
        "separated": min(between) > max(within),
        "methods": result,
    }


def probe_edges(source, row, fields=None, fixed=None):
    gid = row["id"]
    sid = gid.split("__")[-1]
    edits = json.loads((source / sid / "edits.json").read_text())
    if edits["id"] != gid:
        raise ValueError("Different edit protocol")
    edges = {
        "measured": tuple(edits["selected_edge"]),
        "largest_native_difference": tuple(row["pair"]["global_best_edge"]),
    }
    if fields:
        bank = json.loads((fields / sid / "donors.json").read_text())
        targets = json.loads((fixed / row["cohort"] / (sid + ".json")).read_text())
        if bank["id"] != gid or targets["id"] != gid:
            raise ValueError("Different training response or request")
        exclude = {tuple(targets["request"][k]) for k in ("short", "long")} | {
            edges["measured"]
        }
        candidates = [
            (-abs(v), tuple(k))
            for k, v in bank["slopes"]
            if tuple(k) not in exclude and abs(v) > 1e-8
        ]
        if candidates:
            edges["donor_unrequested"] = min(candidates)[1]
    return edges


def measure(study, source, row, config, intersections, fields=None, fixed=None):
    gid = row["id"]
    case = study / gid.split("__")[-1]
    edges = probe_edges(source, row, fields, fixed)
    cache, features, quality, refs = {}, {}, {}, set()
    for arm in ARMS:
        r = json.loads((case / "simulations" / arm / "result.json").read_text())
        if r["protocol"]["id"] != gid or r["protocol"]["arm"] != arm:
            raise ValueError("Different garment or simulation arm")
        drape = r.get("drape", {})
        quality[arm] = {
            k: drape.get(k) for k in ("static", "self_collisions", "body_collisions")
        }
        if r.get("failure"):
            quality[arm]["failure"] = r["failure"]
            continue
        if arm in ARMS[:4]:
            path = Path(drape["final_mesh"]).resolve()
            if path in refs:
                raise ValueError("Reference repeats reuse a mesh")
            refs.add(path)
        features[arm] = extract(r, config, set(edges.values()), cache, intersections)
    output = {}
    if len(refs) == 4:
        for label, e in edges.items():
            output[label] = {
                "edge": list(e),
                "lengths": {arm: f[e][1] for arm, f in features.items()},
                "metrics": {
                    key: comparison({arm: f[e][0][key] for arm, f in features.items()})
                    for key in features["A1"][e][0]
                },
            }
    return {"id": gid, "quality": quality, "edges": output}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "source", "config", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--available-only", action="store_true")
    p.add_argument("--intersections", action="store_true")
    p.add_argument("--donor-fields", type=Path)
    p.add_argument("--fixed", type=Path)
    a = p.parse_args()
    if bool(a.donor_fields) != bool(a.fixed):
        p.error("Supply both donor fields and source requests")
    config = (
        hashlib.sha256(a.config.read_bytes()).hexdigest(),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    roster = json.loads((a.study / "selection.json").read_text())
    if roster != json.loads((a.source / "selection.json").read_text()):
        raise ValueError("Different reference roster")
    a.out.mkdir(parents=True, exist_ok=True)
    for row in roster:
        sid = row["id"].split("__")[-1]
        if a.available_only and not all(
            (a.study / sid / "simulations" / arm / "result.json").exists()
            for arm in ARMS
        ):
            continue
        record_json(
            a.out / (sid + ".json"),
            measure(
                a.study, a.source, row, config, a.intersections, a.donor_fields, a.fixed
            ),
        )
        print(sid, flush=True)
