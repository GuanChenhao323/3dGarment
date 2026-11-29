"""Compare the actual corrected and untreated drafts to independently repeated plain drapes."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from compare_drape_surfaces import read_surface
from drape_cap_intent_pairs import silhouette, verified_material
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import program_twins
from probe_program_cap_ambiguity import canonical
from repair_cap_placement_pairs import shrink_cap
from run_paired_drape import compute
from score_cap_view_alignment import loss
from sewable.gen.schema import text_to_pattern
from trace_alternative_material_edges import distance
from transfer_sleeve_witnesses import cap_edges


def read(path):
    return json.loads(path.read_text())


def run(a):
    reg = read(a.reference / "registration.json")
    if reg["config"] != digest(a.config) or read(a.reference / "summary.json")[
        "registration"
    ] != digest(a.reference / "registration.json"):
        raise ValueError("Different native controls")
    cfg = (
        reg["config"],
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    decisions = read(a.placement / "test.json")["rows"]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "reference": digest(a.reference / "summary.json"),
            "cad": digest(a.repairs / "summary.json"),
            "decisions": digest(a.placement / "test.json"),
            "ids": list(reg["cases"]),
            "endpoint": "two repeat-specific movement effects against both original plain program references; same material joins and front silhouette",
        },
    )
    summary = {}
    for gid, info in reg["cases"].items():
        batch, body, sid = gid.split("__")
        _, _, _, _, neg = program_twins(read(a.cohort / (sid + ".json")), a.dataset)
        geo = canonical(neg)
        caps = list(cap_edges(geo).values())
        edges = [e for t in caps for e in t]
        raw, _, issues = text_to_pattern(
            '{"constraints":[],"quantities":[]}', geometry_text=json.dumps(geo)
        )
        if raw.meta.get("rejected"):
            raise ValueError(issues)
        edited = raw if decisions[gid][1] else shrink_cap(raw, caps)
        tpl = a.reference / sid / "plain" / (sid + "_specification.json")
        if digest(tpl) != info["plain"]["hash"]:
            raise ValueError("Different CAD template")
        surfaces, curves, quality = {}, {}, {}
        for arm, pat in (("reference", None), ("raw", raw), ("edited", edited)):
            if arm == "reference":
                base = tpl.parent
                path = tpl
            else:
                base = a.out / sid / arm
                base.mkdir(exist_ok=True, parents=True)
                path = base / tpl.name
                spec, error = native_edges(read(tpl), pat)
                if error > 1e-4:
                    raise ValueError("Native export lost geometry")
                record_json(path, spec)
            for i in range(2):
                folder = base / str(i)
                file = folder / "result.json"
                proto = {
                    "id": gid,
                    "spec_sha256": digest(path),
                    "config_sha256": cfg[0],
                    "repeat": i,
                }
                if not file.exists() and arm != "reference":
                    folder.mkdir(exist_ok=True)
                    score = compute(
                        path,
                        a.dataset / batch / body / sid / (sid + "_sim.ply"),
                        folder,
                        a,
                    )
                    record_json(file, {**score, "protocol": proto})
                rec = read(file)
                if proto != rec["protocol"]:
                    raise ValueError("Different simulation")
                key = arm + str(i)
                quality[key] = {"failure": rec.get("failure")}
                if not rec.get("failure"):
                    quality[key].update(
                        {
                            k: rec["drape"][k]
                            for k in ("static", "body_collisions", "self_collisions")
                        }
                    )
                    curves[key] = verified_material(rec, path, cfg, edges)
                    surfaces[key] = read_surface(Path(rec["drape"]["final_mesh"]), 10)
        deltas = {}
        if len(surfaces) == 6:
            keys = sorted(surfaces)
            masks = dict(zip(keys, silhouette([surfaces[k] for k in keys])))
            for i in range(2):
                for j in range(2):
                    before, after, ref = (
                        "raw" + str(i),
                        "edited" + str(i),
                        "reference" + str(j),
                    )
                    chord = [
                        distance(v, t) - distance(u, t)
                        for v, u, t in zip(
                            curves[after], curves[before], curves[ref], strict=True
                        )
                    ]
                    deltas[f"{i}_vs_{j}"] = {
                        "front": loss(masks[after], masks[ref])
                        - loss(masks[before], masks[ref]),
                        "chord_per_join": np.reshape(chord, (4, 2))
                        .mean(axis=1)
                        .tolist(),
                    }
        summary[gid] = {"quality": quality, "changes": deltas}
    record_json(a.out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "reference",
        "placement",
        "cohort",
        "repairs",
        "dataset",
        "config",
        "texture",
        "system-dir",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--idle-card", action="store_true")
    run(p.parse_args())
