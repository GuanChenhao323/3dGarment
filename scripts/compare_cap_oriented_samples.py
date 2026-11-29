"""Compare geometric fields from StEm-Net's exact sparse inputs on the same physical probes."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from compare_stemnet_cap_fields import cost
from estimate_cap_fullness_from_surface import candidate_fields, field
from scipy.spatial import cKDTree
from score_cap_local_surfaces import case_geometry
from test_stemnet_cap_drapes import digest, oriented_samples, read, write_once


def sample_fields(cloud, queries):
    tree = cKDTree(cloud[:, :3])
    dist, ids = tree.query(queries, k=8)
    spacing = tree.query(cloud[:, :3], k=5)[0][:, -1] / 2
    off = queries[:, None] - cloud[ids, :3]
    height = np.sum(off * cloud[ids, 3:6], axis=2)
    beyond = np.maximum(np.sqrt(np.maximum(0, dist**2 - height**2)) - spacing[ids], 0)
    disk = np.sqrt(height**2 + beyond**2).min(axis=1)
    return {"points": np.minimum(dist[:, 0] / .01, 1), "disks": np.minimum(disk / .01, 1)}


def score(a, gid, view, normalizer):
    sid = gid.split("__")[-1]
    meshes, points, sites, _, _ = case_geometry(a, gid, view)
    old = read(a.learned / (sid + ".json"))
    cad = read(a.cad / (sid + ".json"))
    if old["id"] != gid or cad["id"] != gid:
        raise ValueError("Mismatched garment")
    clouds = {}
    for k in meshes:
        parent = a.candidates if k[:-1] in ("repair", "keep") else a.references
        rec = read(parent / sid / k[:-1] / k[-1] / "result.json")
        path = Path(rec["drape"]["final_mesh"])
        if digest(path) != view["renders"][k]["mesh"]:
            raise ValueError("Different observation")
        seed = int.from_bytes(hashlib.sha256((gid + "/" + k).encode()).digest()[:4], "big")
        clouds[k] = oriented_samples(normalizer.normalize(trimesh.load(path, process=False)), seed)
        if clouds[k].shape != (5120, 7):
            raise ValueError("Different encoder sampling budget")
    margins = {}
    for j, (probes, _, _) in candidate_fields(meshes, points, sites).items():
        queries = probes / 1000 + normalizer.translation
        fields = {}
        for k in clouds:
            fields[k] = sample_fields(clouds[k], queries)
            fields[k]["exact"] = np.minimum(field(probes, meshes[k]), 10) / 10
        left, right = "repair" + str(j), "keep" + str(j)
        for h in ("gather", "plain"):
            for i in range(2):
                k, name = h + str(i), f"{h}{i}_vs_{j}"
                if name not in old["margins"]:
                    continue
                result = {m: cost(fields[k][m], fields[left][m], fields[right][m]) for m in fields[k]}
                if not np.isclose(result["exact"], old["margins"][name]["exact"], rtol=0, atol=1e-10):
                    raise ValueError("Exact probe locations or geometry changed")
                for m in ("points", "disks"):
                    result[m + "_target"] = cost(fields[k][m], fields[left]["exact"], fields[right]["exact"])
                    result[m + "_candidates"] = cost(fields[k]["exact"], fields[left][m], fields[right][m])
                result["learned"] = old["margins"][name]["learned"]
                margins[name] = result
    methods = {}
    for m in ("exact", "learned", "points", "disks", "points_target", "disks_target",
              "points_candidates", "disks_candidates"):
        correct, passed = 0, []
        for i in range(2):
            for j in range(2):
                values = [margins.get(f"{h}{i}_vs_{j}", {}).get(m) for h in ("gather", "plain")]
                pair = [None if v is None or v == 0 else int(v > 0) for v in values]
                correct += int(pair[0] == 1) + int(pair[1] == 0)
                passed.append(None not in pair and cad["binary_actions"]["".join(map(str, pair))]["joint"])
        methods[m] = {"correct": correct, "intent": correct == 8, "cad": all(passed)}
        if m in ("exact", "learned") and any(v != old["methods"][m][k] for k,v in methods[m].items()):
            raise ValueError("Existing field decisions failed replay")
    return {"id": gid, "methods": methods, "margins": margins}


def run(a):
    os.chdir(a.source)
    sys.path[:0] = [str(a.source), str(a.source / "src/external/Hunyuan3D"), str(a.source / "src/external/GarmentCode")]
    from src.util.udf_sampling import Normalizer

    normalizer = Normalizer(str(a.body))
    if normalizer.base_scaling != .01:
        raise ValueError("Different normalization")
    a.out.mkdir(parents=True, exist_ok=True)
    view = read(a.images / "summary.json")
    write_once(a.out / "protocol.json", {"source": digest(Path(__file__)), "learned": digest(a.learned / "protocol.json"),
               "images": digest(a.images / "summary.json"), "sample_source": digest(Path(__file__).with_name("test_stemnet_cap_drapes.py")),
               "disk": "8 nearest centers; radius is half distance to fourth other sample; fields clipped at 10 mm"})
    totals = {}
    for gid in list(view)[:a.limit]:
        path = a.out / (gid.split("__")[-1] + ".json")
        if not path.exists():
            write_once(path, score(a, gid, view[gid], normalizer))
        r = read(path)
        if r["id"] != gid:
            raise ValueError("Different saved donor")
        for method, values in r["methods"].items():
            count = totals.setdefault(method, dict.fromkeys(values, 0))
            for k, v in values.items():
                count[k] += v
    if a.limit is None:
        write_once(a.out / "summary.json", {"designs": len(view), "methods": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "references", "candidates", "source", "body", "cad", "learned", "out"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.infer_joins = True
    run(a)
