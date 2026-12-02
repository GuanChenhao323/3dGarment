"""Transfer verified material knots to the released clothed surface and score local drapes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from test_frozen_seam_memory import sha
from trace_draped_seams import directed, extract_curves

TOL_MM = .001


def release_curves(folder, sid, source):
    meshes = [trimesh.load(folder / (sid + "_" + name + ".ply"), process=False, force="mesh")
              for name in ("boxmesh", "sim")]
    rest, final = meshes
    if (len(rest.vertices) != len(final.vertices) or not np.array_equal(rest.faces, final.faces)
            or rest.visual.kind != "texture" or final.visual.kind != "texture"
            or not np.array_equal(rest.visual.uv, final.visual.uv)):
        raise ValueError("Release topology or material UV ordering differs")
    edges = set(map(tuple, np.sort(rest.edges_unique, axis=1).tolist()))
    return registered_curves(np.asarray(rest.vertices) * 10, np.asarray(final.vertices) * 10, edges, source)


def registered_curves(rest_mm, xyz, edges, source):
    tree = cKDTree(rest_mm)
    curves, misses = {}, {}
    for i, points in source.items():
        groups = tree.query_ball_point(points, TOL_MM)
        if any(len(g) == 0 for g in groups):
            misses[i] = "unmatched_knot"
            continue
        if any(np.max(np.linalg.norm(xyz[g] - xyz[j], axis=1)) > TOL_MM for g in groups for j in g):
            misses[i] = "split_copies_disagree"
            continue
        if any(not any((min(a,b), max(a,b)) in edges for a in first for b in second)
               for first, second in zip(groups, groups[1:])):
            misses[i] = "no_material_edge"
            continue
        curves[i] = np.array([np.mean(xyz[g], axis=0) for g in groups])
    return curves, misses


def curve_distance(a, b):
    return (directed(a, b)["mean_mm"] + directed(b, a)["mean_mm"]) / 2


def run(dataset, assembly, drapes, out):
    out.mkdir(exist_ok=False, parents=True)
    selected = json.loads((drapes / "protocol.json").read_text())["ids"]
    results = []
    for rid in selected:
        batch, body, sid = rid.split(":")[0].split("__")
        folder = dataset / batch / body / sid
        for entry in assembly.glob("position_*.json"):
            data = json.loads(entry.read_text())
            if data["original"] == sha(folder / (sid + "_specification.json")):
                break
        else:
            raise ValueError("Missing original assembly")
        pos = data["position"]
        case = drapes / str(pos)
        scores = json.loads((case / "summary.json").read_text())
        by_input, predictions = {}, {}
        for arm, s in scores.items():
            result = case / arm / "result.json"
            key = data["arms"][arm].get("spec_sha256")
            if result.is_file():
                record = json.loads(result.read_text())
                if not record.get("drape"):
                    predictions[arm] = {}
                    continue
                path = Path(record["drape"]["final_mesh"]).parent
                predictions[arm] = extract_curves(path, sid, include_rest=True)
                if key:
                    by_input[key] = predictions[arm]
        for arm in scores:
            if arm not in predictions:
                predictions[arm] = by_input[data["arms"][arm]["spec_sha256"]]
        src = {i: predictions["native"][i][0] for i in data["stitches"] if i in predictions["native"]}
        ref, misses = release_curves(folder, sid, src)
        common = sorted(set(ref).intersection(*(v.keys() for v in predictions.values())))
        details = {}
        for arm, pred in predictions.items():
            d = {target: [] for target in ("release", "native", "native_repeat")}
            for j in common:
                d["release"].append(curve_distance(pred[j][1], ref[j]))
                for target in ("native", "native_repeat"):
                    d[target].append(curve_distance(pred[j][1], predictions[target][j][1]))
            details[arm] = d
            results.append(dict(position=pos, arm=arm, requested=len(data["stitches"]),
                                matched=len(common), knots=sum(len(ref[j]) for j in common),
                                **{key+"_mm": float(np.mean(values)) if values else "" for key, values in d.items()}))
        (out / (str(pos)+".json")).write_text(json.dumps(dict(source_sha=sha(entry), ids=common,
                unmatched=misses, knots={j: len(ref[j]) for j in common}, scores=details), indent=2))
    with (out / "aggregate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "assembly", "drapes", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    run(args.dataset, args.assembly, args.drapes, args.out)
