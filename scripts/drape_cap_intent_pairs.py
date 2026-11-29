"""Test if target drape observations distinguish programs with identical flat inputs."""

import argparse
import hashlib
import json
import random
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from compare_drape_surfaces import read_surface
from drape_restored_caps import material
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from run_paired_drape import compute
from sewable.core.pattern import load_garmentcode
from sewable.harvest.reinstantiate import _plain
from trace_alternative_material_edges import distance
from transfer_sleeve_witnesses import cap_edges


def prepare(a):
    summary = json.loads((a.pairs / "summary.json").read_text())
    eligible = []
    for f in a.pairs.glob("rand*.json"):
        r = json.loads(f.read_text())
        for g in r["cases"]:
            if (g["condition"], g["mask"], g["same_flat_input"]) == (
                "bilateral",
                "all_caps",
                True,
            ):
                eligible.append((r["id"], g["lengths"], r["inputs"]))
    if len(eligible) != summary["groups"].get("bilateral/all_caps", {}).get(
        "same_flat_input", 0
    ):
        raise ValueError("Different eligibility")
    roster = sorted(
        eligible, key=lambda row: hashlib.sha256(row[0].encode()).hexdigest()
    )[:a.count]
    selection = f"first {a.count} hash-ranked bilateral all-cap collisions with identical complete flat CAD"
    if a.count == 2:
        selection = "first two hash-ranked bilateral all-cap collisions with identical complete flat CAD"
    if a.missed_placement:
        results = json.loads(a.missed_placement.read_text())["rows"]
        if set(results) != {r[0] for r in eligible}:
            raise ValueError("Placement and collision cohorts differ")
        roster = sorted(r for r in eligible if results[r[0]] == [1, 1])
        if not roster:
            raise ValueError("No missed damaged drafts in the supplied cohort")
        selection = "all damaged twins retained as gathered by frozen placement classifier " + digest(a.missed_placement)
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for gid, lens, hashes in roster:
        batch, body, sid = gid.split("__")
        src = a.dataset / batch / body / sid
        yp, bp = [
            src / (sid + s) for s in ("_design_params.yaml", "_body_measurements.yaml")
        ]
        if [digest(yp), digest(bp)] != hashes:
            raise ValueError("Changed original program")
        specs = {}
        for name, factor in (("plain", 1.0), ("gather", 1.2)):
            design = yaml.safe_load(yp.read_text())["design"]
            for sub in (design, design["left"]):
                sub["sleeve"]["connect_ruffle"]["v"] = factor
            seed = int(hashlib.sha256(gid.encode()).hexdigest()[:8], 16)
            random.seed(seed)
            np.random.seed(seed)
            native = _plain(
                MetaGarment(sid, BodyParameters(str(bp)), design).assembly().spec
            )
            folder = a.out / sid / name
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / (sid + "_specification.json")
            record_json(target, native)
            obj = canonical(load_garmentcode(native))
            e = cap_edges(obj)["left", "f"]
            values = oriented_lengths(obj)[e]
            if (name == "gather" and list(values) != lens) or abs(
                values[0] / factor - values[1]
            ) > 3:
                raise ValueError(
                    "Native candidate does not reproduce its registered target"
                )
            specs[name] = {"hash": digest(target), "edges": e}
        meta[gid] = specs
    record_json(
        a.out / "registration.json",
        {
            "source": digest(Path(__file__)),
            "pairs": digest(a.pairs / "summary.json"),
            "config": digest(a.config),
            "selection": selection,
            "cases": meta,
            "endpoint": "independent-repeat nearest reference by front silhouette (2 mm pixels, body frame) and mean normalized chord error on both target material edges",
        },
    )


def silhouette(meshes):
    xy = [v[:, :2] for v, _ in meshes]
    lo = np.floor(np.vstack(xy).min(axis=0) / 2) - 1
    hi = np.ceil(np.vstack(xy).max(axis=0) / 2) + 1
    size = tuple((hi - lo + 1).astype(int))
    masks = []
    for pts, (_, faces) in zip(xy, meshes):
        image = Image.new("1", size)
        draw = ImageDraw.Draw(image)
        pixels = np.rint(pts / 2 - lo).astype(int)
        for triangle in pixels[faces]:
            draw.polygon([tuple(p) for p in triangle.tolist()], fill=1)
        masks.append(np.asarray(image, dtype=bool))
    return masks


def margins(dist):
    scores = {}
    for view, other in (("plain", "gather"), ("gather", "plain")):
        for i, j in ((0, 1), (1, 0)):
            query = view + str(i)
            correct = dist[tuple(sorted((query, view + str(j))))]
            wrong = dist[tuple(sorted((query, other + str(j))))]
            scores[query] = wrong - correct
    return scores


def verified_material(rec, path, cfg, edges):
    proto = rec["protocol"]
    if digest(path) != proto["spec_sha256"]:
        raise ValueError("Registered specification changed")
    final_spec = Path(rec["drape"]["final_mesh"]).with_name(path.name)
    emitted_hash = digest(final_spec)
    if emitted_hash != proto["spec_sha256"]:
        from pygarment.pattern.core import BasicPattern

        expected = json.loads(path.read_text())
        expected["pattern"].setdefault("panel_order", BasicPattern(str(path)).panel_order())
        if json.loads(final_spec.read_text()) != expected:
            raise ValueError("Native export changed the registered pattern")
    evidence = {**rec, "protocol": {**proto, "spec_sha256": emitted_hash}}
    return material(evidence, cfg, edges)


def run(a):
    reg = json.loads((a.out / "registration.json").read_text())
    supported = {digest(Path(__file__)), "306071f7cc985acc56e49cec9ea78b51e98578ae0f6a6ce4992b54142ee4f996",
                 "91e43334e39c93f12b7df3f4f655960387f8ab370c8bbebe7a2064db23dba823",
                 "85d5ffdac64958a3fcf92b23f07eaf303d8849b5f8c571b536e7ff0e824161a9"}
    if reg["source"] not in supported or reg["config"] != digest(a.config):
        raise ValueError("Native protocol changed")
    cfg = (
        reg["config"],
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    all_scores = {}
    for gid, info in reg["cases"].items():
        batch, body, sid = gid.split("__")
        curves, meshes, quality = {}, {}, {}
        for i in range(2):
            for name in ("plain", "gather"):
                key = name + str(i)
                arm = a.out / sid / name
                path = arm / (sid + "_specification.json")
                proto = {
                    "id": gid,
                    "spec_sha256": digest(path),
                    "config_sha256": cfg[0],
                    "repeat": i,
                }
                if proto["spec_sha256"] != info[name]["hash"]:
                    raise ValueError("Changed candidate geometry")
                folder = arm / str(i)
                folder.mkdir(exist_ok=True)
                file = folder / "result.json"
                if not file.exists():
                    ref = a.dataset / batch / body / sid / (sid + "_sim.ply")
                    record_json(
                        file, {**compute(path, ref, folder, a), "protocol": proto}
                    )
                rec = json.loads(file.read_text())
                if rec["protocol"] != proto:
                    raise ValueError("Wrong replicate")
                quality[key] = {"failure": rec.get("failure")}
                if rec.get("failure"):
                    continue
                quality[key].update(
                    {
                        k: rec["drape"][k]
                        for k in ("static", "self_collisions", "body_collisions")
                    }
                )
                edges = [tuple(e) for e in info[name]["edges"]]
                curves[key] = verified_material(rec, path, cfg, edges)
                meshes[key] = read_surface(Path(rec["drape"]["final_mesh"]), 10)
        scores = {"quality": quality}
        if len(meshes) == 4:
            keys = sorted(meshes)
            masks = dict(zip(keys, silhouette([meshes[k] for k in keys])))
            distances = {"front": {}, "local_material": {}}
            for x, y in combinations(keys, 2):
                distances["front"][x, y] = float(
                    (masks[x] ^ masks[y]).sum() / (masks[x] | masks[y]).sum()
                )
                distances["local_material"][x, y] = float(
                    np.mean([distance(c, d) for c, d in zip(curves[x], curves[y])])
                )
            scores["margins"] = {n: margins(d) for n, d in distances.items()}
            scores["distances"] = {
                n: {"/".join(k): v for k, v in d.items()} for n, d in distances.items()
            }
        all_scores[gid] = scores
    record_json(
        a.out / "summary.json",
        {"registration": digest(a.out / "registration.json"), "cases": all_scores},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "run"))
    for name in ("dataset", "config", "out", "pairs", "texture", "system-dir"):
        p.add_argument(
            "--" + name, type=Path, required=name in ("dataset", "config", "out")
        )
    p.add_argument("--idle-card", action="store_true")
    p.add_argument("--missed-placement", type=Path)
    p.add_argument("--count", type=int, default=2)
    args = p.parse_args()
    if args.count < 1 or (args.missed_placement and args.count != 2):
        p.error("Choose a positive count or use the full missed-placement roster")
    if args.phase == "prepare" and not args.pairs:
        p.error("Pass --pairs for registration")
    if args.phase == "run" and not (args.texture and args.system_dir):
        p.error("Native run needs texture and system directory")
    (prepare if args.phase == "prepare" else run)(args)
