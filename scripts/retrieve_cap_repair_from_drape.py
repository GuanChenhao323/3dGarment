"""Choose between preserving and repairing one observed cut using independent drape queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from anchor_cap_repairs import anchored
from compare_drape_surfaces import read_surface
from drape_cap_intent_pairs import silhouette, verified_material
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from run_paired_drape import compute
from score_cap_view_alignment import loss
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import text_to_pattern
from trace_alternative_material_edges import distance
from transfer_sleeve_witnesses import cap_edges


def read(path):
    return json.loads(path.read_text())


def candidates(source):
    # Both candidates inherit the same native placement and assembly metadata.
    # Decode only the observed cut and stitch incidence for the geometric edit.
    geometry = canonical(load_garmentcode(source))
    keep, _, issues = text_to_pattern('{"constraints":[],"quantities":[]}',
                                      geometry_text=json.dumps(geometry))
    if keep.meta.get("rejected"):
        raise ValueError(issues)
    caps = cap_edges(geometry)
    repair = anchored(keep, list(caps.values()), True, True)
    return {k: native_edges(source, p)[0] for k, p in
            (("keep", keep), ("repair", repair))}, caps["left", "f"]


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    reg = read(a.references / "registration.json")
    stamp = digest(a.references / "registration.json")
    if reg["config"] != digest(a.config) or read(a.references / "summary.json")["registration"] != stamp:
        raise ValueError("Reference cohort or simulation parameters changed")
    archived = a.anchor_control is not None
    if archived:
        controls = read(a.anchor_control / "protocol.json")
        if (controls["anchor_control"] != digest(a.raw_control / "summary.json")
                or controls["reference"] != digest(a.references / "summary.json")
                or controls["config"] != reg["config"]
                or set(controls["ids"]) != set(reg["cases"])):
            raise ValueError("Archived candidates refer to different observations")
    cfg = reg["config"], yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    record_json(a.out / "protocol.json", {
        "source": digest(Path(__file__)), "reference_registration": stamp,
        "anchor_code": digest(Path(__file__).with_name("anchor_cap_repairs.py")),
        "input": ("damaged twin with archived untreated and anchored simulations" if archived
                  else "gathered twin flat cut with its native layout shared by both candidates"),
        "archived_controls": ([digest(f / "summary.json") for f in (a.raw_control, a.anchor_control)]
                              if archived else None),
        "endpoint": "compare keep vs anchored repair to both target program states with separate simulations; strict positive query margin",
    })
    summary = {}
    for gid, info in reg["cases"].items():
        batch, body, sid = gid.split("__")
        folder = a.references / sid
        name = sid + "_specification.json"
        source = folder / "gather" / name
        if digest(source) != info["gather"]["hash"]:
            raise ValueError("Changed observation")
        if archived:
            edges = [tuple(e) for e in info["gather"]["edges"]]
        else:
            specs, edges = candidates(read(source))
            if specs["keep"] == specs["repair"]:
                raise ValueError("Identical candidate actions")
        curves, meshes, quality = {}, {}, {}
        for action in ("keep", "repair", "plain", "gather"):
            candidate = action in ("keep", "repair")
            base = (a.out / sid if candidate else folder) / action
            if archived and candidate:
                base = (a.raw_control / sid / "raw" if action == "keep"
                        else a.anchor_control / sid / "edited")
            path = base / name
            if candidate and not archived:
                base.mkdir(parents=True, exist_ok=True)
                record_json(path, specs[action])
            elif not candidate and digest(path) != info[action]["hash"]:
                raise ValueError("Changed target specification")
            for i in range(2):
                key = action + str(i)
                result = base / str(i) / "result.json"
                proto = {"id": gid, "spec_sha256": digest(path), "config_sha256": cfg[0], "repeat": i}
                if candidate and not archived and not result.exists():
                    obs = a.dataset / batch / body / sid / (sid + "_sim.ply")
                    record_json(result, {**compute(path, obs, result.parent, a), "protocol": proto})
                rec = read(result)
                if rec["protocol"] != proto:
                    raise ValueError("Wrong geometry, config or repeat")
                quality[key] = {"failure": rec.get("failure")}
                if rec.get("failure"):
                    continue
                drape = rec["drape"]
                quality[key].update({k: drape[k] for k in ("static", "self_collisions", "body_collisions")})
                curves[key] = verified_material(rec, path, cfg, edges)
                meshes[key] = read_surface(Path(drape["final_mesh"]), 10)
        masks = dict(zip(meshes, silhouette(list(meshes.values())))) if meshes else {}
        margins = {}
        for query, correct, wrong in (("plain", "repair", "keep"), ("gather", "keep", "repair")):
            for i in range(2):
                for j in range(2):
                    q, c, w = query + str(i), correct + str(j), wrong + str(j)
                    if not all(k in masks for k in (q, c, w)):
                        continue
                    distal = [distance(v, z) - distance(u, z)
                              for v, u, z in zip(curves[w], curves[c], curves[q], strict=True)]
                    margins[q + "_vs_" + str(j)] = {
                        "front": loss(masks[q], masks[w]) - loss(masks[q], masks[c]),
                        "local_material": float(np.mean(distal)),
                    }
        summary[gid] = {"quality": quality, "margins": margins}
        (a.out / sid).mkdir(exist_ok=True)
        record_json(a.out / sid / "scores.json", summary[gid])
    record_json(a.out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("references", "dataset", "config", "texture", "system-dir", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--idle-card", action="store_true")
    p.add_argument("--raw-control", type=Path)
    p.add_argument("--anchor-control", type=Path)
    args = p.parse_args()
    if bool(args.raw_control) != bool(args.anchor_control):
        p.error("Archived scoring requires both raw and anchor controls")
    run(args)
