"""Match NeuralTailor's 2,000 inputs per drape and execute each paired action decision."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from compare_drape_surfaces import sample_points
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from scipy.spatial import cKDTree
from score_cap_local_surfaces import case_geometry
from test_cap_scan_translation import mean_distance


def point_choices(a, gid, item):
    meshes, _, sites, _, _ = case_geometry(a, gid, item)
    pts = {}
    for k, mesh in meshes.items():
        seed = int.from_bytes(
            hashlib.sha256((gid + "/" + k).encode()).digest()[:4], "big"
        )
        pts[k] = sample_points(mesh, 2000, seed)
    trees = {k: cKDTree(v) for k, v in pts.items()}
    choices = {"local_cloud": {}, "global_cloud": {}}
    for j in range(2):
        actions = ["repair" + str(j), "keep" + str(j)]
        if not all(k in sites for k in actions):
            continue
        support = cKDTree(np.concatenate([sites[k] for k in actions]))
        near = {k: v[support.query(v)[0] <= 50] for k, v in pts.items()}
        for target in ("plain0", "plain1", "gather0", "gather1"):
            if target not in pts:
                continue
            for name, samples in (("local_cloud", near), ("global_cloud", pts)):
                key = f"{target}_vs_{j}"
                if a.sparse_control and len(samples[target]):
                    for kind in ("one_way_points", "one_way_mesh"):
                        costs = [
                            trees[k].query(samples[target])[0].mean()
                            if kind == "one_way_points"
                            else mean_distance(samples[target], meshes[k])
                            for k in actions
                        ]
                        choices.setdefault(name + "/" + kind, {})[key] = (
                            None if costs[0] == costs[1] else int(costs[1] < costs[0])
                        )
                if any(not len(samples[k]) for k in [target, *actions]):
                    continue
                ds = [
                    sum(
                        trees[dst].query(samples[src])[0].mean()
                        for src, dst in ((action, target), (target, action))
                    )
                    / 2
                    for action in actions
                ]
                choices[name][f"{target}_vs_{j}"] = (
                    None if ds[0] == ds[1] else int(ds[1] < ds[0])
                )
    return choices


def run(a):
    imgs = read(a.images / "summary.json")
    stamp = digest(a.images / "summary.json")
    if (
        read(a.nt / "protocol.json")["images"] != stamp
        or not read(a.nt / "protocol.json")["mapped_stitches"]
    ):
        raise ValueError(
            "Expected the repaired stitch readout on the identical mesh roster"
        )
    if (
        read(a.cad / "protocol.json")["local"] != digest(a.control / "protocol.json")
        or read(a.control / "protocol.json")["images"] != stamp
    ):
        raise ValueError("Different native CAD trial")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "images": stamp,
            "cad": digest(a.cad / "summary.json"),
            "nt": digest(a.nt / "summary.json"),
            "points": 2000,
            "sparse_control": digest(a.sparse_control / "summary.json")
            if a.sparse_control
            else None,
        },
    )
    summary = {}
    for gid, item in imgs.items():
        name = gid.split("__")[-1] + ".json"
        f = a.out / name
        if not f.exists():
            pred, cad = read(a.nt / name), read(a.cad / name)
            if pred["id"] != gid or cad["id"] != gid:
                raise ValueError("Different reconstructed garment")
            choices = point_choices(a, gid, item)
            if a.sparse_control:
                prev = read(a.sparse_control / name)
                if prev["id"] != gid or any(
                    choices[k] != prev["choices"][k]
                    for k in ("local_cloud", "global_cloud")
                ):
                    raise ValueError("Original matched point sets did not replay")
            choices["learned_outlines"] = pred["comparisons"]
            choices["learned_direct"] = {
                f"{k}_vs_{j}": v["decision"]
                for k, v in pred["reconstructions"].items()
                if k.startswith(("gather", "plain"))
                for j in range(2)
            }
            results = {}
            for method, values in choices.items():
                correct, passed = 0, []
                for i in range(2):
                    for j in range(2):
                        actions = [
                            values.get(f"{h}{i}_vs_{j}") for h in ("gather", "plain")
                        ]
                        correct += (actions[0] == 1) + (actions[1] == 0)
                        passed.append(
                            None not in actions
                            and bool(
                                cad["binary_actions"]["".join(map(str, actions))][
                                    "joint"
                                ]
                            )
                        )
                results[method] = {
                    "correct": correct,
                    "intent": correct == 8,
                    "cad": all(passed),
                }
            record_json(f, {"id": gid, "choices": choices, "results": results})
        case = read(f)
        if case["id"] != gid:
            raise ValueError("Unexpected saved case")
        for method, result in case["results"].items():
            counts = summary.setdefault(method, {"correct": 0, "intent": 0, "cad": 0})
            for k, v in result.items():
                counts[k] += v
    record_json(a.out / "summary.json", {"garments": len(imgs), "methods": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "references", "candidates", "control", "cad", "nt", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--sparse-control", type=Path)
    args = parser.parse_args()
    args.infer_joins = True
    run(args)
