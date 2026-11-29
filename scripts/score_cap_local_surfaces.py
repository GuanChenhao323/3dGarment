"""Score an unmarked target surface near sewing lines known only on the candidates."""

import argparse
import hashlib
from pathlib import Path

import igl
import numpy as np
from compare_drape_surfaces import read_surface, sample_points
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from scipy.spatial import cKDTree
from trace_draped_seams import read_obj


def cap_sites(mesh, sid, spec):
    stitches = read(spec)["pattern"]["stitches"]
    pairs = {
        frozenset((f"{side}_sleeve_{half}", f"{side}_{half}torso"))
        for side in ("left", "right")
        for half in ("f", "b")
    }
    by_pair = {}
    for i, stitch in enumerate(stitches):
        panel_names = {e["panel"] for e in stitch if isinstance(e, dict)}
        pair = frozenset(panel_names)
        if pair in pairs:
            if pair in by_pair:
                raise ValueError(
                    "Multiple candidate joins for one registered sleeve role"
                )
            by_pair[pair] = "stitch_" + str(i)
    if by_pair.keys() != pairs:
        raise ValueError("Expected four sewn cap joins")
    ids = set(by_pair.values())
    path = mesh.with_name(sid + "_sim_segmentation.txt")
    labels = [set(line.split(",")) & ids for line in path.read_text().splitlines()]
    vertices, _ = read_obj(mesh)
    if len(labels) != len(vertices) or set.union(*labels) != ids:
        raise ValueError("Candidate cap labels do not match native mesh")
    return vertices[[bool(s) for s in labels]], digest(path)


def trial(a, gid, case):
    sid = gid.split("__")[-1]
    baseline = read(a.global_scores / (sid + ".json"))
    if baseline["id"] != gid:
        raise ValueError("Changed surface control")
    meshes, points, sites, hashes = {}, {}, {}, {}
    for arm in ("keep", "repair", "plain", "gather"):
        candidate = arm in ("keep", "repair")
        parent = (a.candidates if candidate else a.references) / sid / arm
        for i in range(2):
            k = arm + str(i)
            rec = read(parent / str(i) / "result.json")
            if rec["protocol"]["id"] != gid or rec["protocol"]["repeat"] != i:
                raise ValueError("Wrong drape record")
            if rec.get("failure"):
                continue
            mesh = Path(rec["drape"]["final_mesh"])
            if digest(mesh) != case["renders"][k]["mesh"]:
                raise ValueError("Drape differs from registered observation")
            meshes[k] = read_surface(mesh, 10)
            seed = int.from_bytes(
                hashlib.sha256((gid + "/" + k).encode()).digest()[:4], "big"
            )
            points[k] = sample_points(meshes[k], 20000, seed)
            if candidate:
                spec = parent / (sid + "_specification.json")
                if digest(spec) != rec["protocol"]["spec_sha256"]:
                    raise ValueError("Unverified candidate pattern")
                sites[k], hashes[k] = cap_sites(mesh, sid, spec)
    rows = {}
    for j in range(2):
        actions = ["keep" + str(j), "repair" + str(j)]
        if not all(k in sites for k in actions):
            continue
        region = cKDTree(np.concatenate([sites[k] for k in actions]))
        distances = {k: region.query(v)[0] for k, v in points.items()}
        for target in ("plain0", "plain1", "gather0", "gather1"):
            if target not in meshes:
                continue
            key = f"{target}_vs_{j}"
            rows[key] = row = {}
            for action in actions:
                arm = action[:-1]
                by_direction = []
                for src, dst in ((action, target), (target, action)):
                    squared, _, _ = igl.point_mesh_squared_distance(
                        points[src], *meshes[dst]
                    )
                    errors = np.sqrt(np.maximum(squared, 0))
                    by_direction.append(
                        {
                            radius: errors[distances[src] <= radius]
                            for radius in (25, 50, 100, np.inf)
                        }
                    )
                for radius in (25, 50, 100, np.inf):
                    samples = [v[radius] for v in by_direction]
                    cost = (
                        float(np.mean([v.mean() for v in samples]))
                        if all(map(len, samples))
                        else None
                    )
                    if np.isinf(radius):
                        if not np.isclose(
                            cost, baseline["distances_mm"][key][arm], rtol=0, atol=1e-9
                        ):
                            raise ValueError("Whole-surface control did not replay")
                    else:
                        row.setdefault(str(radius), {})[arm] = {
                            "cost_mm": cost,
                            "n": list(map(len, samples)),
                        }
    return {"id": gid, "candidate_labels": hashes, "scores": rows}


def run(a):
    groups = read(a.images / "summary.json")
    if read(a.global_scores / "protocol.json")["images"] != digest(
        a.images / "summary.json"
    ):
        raise ValueError("Incompatible global control")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "images": digest(a.images / "summary.json"),
            "global_control": digest(a.global_scores / "protocol.json"),
            "primary_radius_mm": 50,
        },
    )
    counts = {str(r): {"contrasts": 0, "garments": 0} for r in (25, 50, 100)}
    for gid, case in groups.items():
        path = a.out / (gid.split("__")[-1] + ".json")
        if not path.exists():
            record_json(path, trial(a, gid, case))
        result = read(path)
        if result["id"] != gid:
            raise ValueError("Unexpected case")
        for r, count in counts.items():
            successes = 0
            for k, scores in result["scores"].items():
                keep, repair = (scores[r][act]["cost_mm"] for act in ("keep", "repair"))
                if keep is not None and repair is not None:
                    successes += (
                        keep < repair if k.startswith("gather") else repair < keep
                    )
            count["contrasts"] += successes
            count["garments"] += successes == 8
    record_json(a.out / "summary.json", {"garments": len(groups), "counts": counts})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "references", "candidates", "global-scores", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
