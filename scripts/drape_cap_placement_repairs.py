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
    decisions = read(a.placement / "test.json")["rows"]
    a.out.mkdir(exist_ok=True, parents=True)
    config = yaml.safe_load(a.config.read_text())
    cases = reg["cases"]
    if a.anchor_control:
        control = read(a.anchor_control / "protocol.json")
        if (
            control["reference"] != digest(a.reference / "summary.json")
            or control["cad"] != digest(a.repairs / "summary.json")
            or control["decisions"] != digest(a.placement / "test.json")
            or set(read(a.anchor_control / "summary.json")) != set(cases)
        ):
            raise ValueError("Different midpoint control")
    if a.extend_unsettled:
        baseline = read(a.extend_unsettled / "summary.json")
        prior = read(a.extend_unsettled / "protocol.json")
        if (
            set(baseline) != set(cases)
            or prior["reference"] != digest(a.reference / "summary.json")
            or prior["cad"] != digest(a.repairs / "summary.json")
            or prior["decisions"] != digest(a.placement / "test.json")
        ):
            raise ValueError("Incompatible previous trial")
        cases = {
            gid: info
            for gid, info in cases.items()
            if any(q.get("static") is False for q in baseline[gid]["quality"].values())
        }
        config["sim"]["config"]["max_sim_steps"] *= 2
        a.config = a.out / "extended_config.yaml"
        record_json(a.config, config)
    cfg = digest(a.config), config["sim"]["config"]["resolution_scale"]
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "reference": digest(a.reference / "summary.json"),
            "cad": digest(a.repairs / "summary.json"),
            "decisions": digest(a.placement / "test.json"),
            "ids": list(cases),
            "anchor_control": (
                digest(a.anchor_control / "summary.json") if a.anchor_control else None
            ),
            "config": cfg[0],
            "previous": (
                digest(a.extend_unsettled / "summary.json")
                if a.extend_unsettled
                else None
            ),
            "endpoint": "two repeat-specific movement effects against both original plain program references; same material joins and front silhouette",
        },
    )
    summary = {}
    for gid, info in cases.items():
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
        if decisions[gid][1]:
            edited = raw
        elif a.anchor_control:
            from anchor_cap_repairs import anchored

            edited = anchored(raw, caps, True, True)
        else:
            edited = shrink_cap(raw, caps)
        tpl = a.reference / sid / "plain" / (sid + "_specification.json")
        if digest(tpl) != info["plain"]["hash"]:
            raise ValueError("Different CAD template")
        surfaces, curves, quality = {}, {}, {}
        for arm, pat in (("reference", None), ("raw", raw), ("edited", edited)):
            if arm == "reference":
                base = a.out / sid / arm if a.extend_unsettled else tpl.parent
                base.mkdir(exist_ok=True, parents=True)
                path = tpl
            else:
                base = a.out / sid / arm
                base.mkdir(exist_ok=True, parents=True)
                path = base / tpl.name
                spec, error = native_edges(read(tpl), pat)
                if error > 1e-4:
                    raise ValueError("Native export lost geometry")
                record_json(path, spec)
                if a.extend_unsettled and digest(path) != digest(
                    a.extend_unsettled / sid / arm / path.name
                ):
                    raise ValueError("Different candidate specification")
            for i in range(2):
                folder = base / str(i)
                file = folder / "result.json"
                if a.anchor_control and arm == "raw":
                    control_dir = a.anchor_control / sid / arm
                    if digest(control_dir / path.name) != digest(path):
                        raise ValueError("Archived untreated geometry differs")
                    file = control_dir / str(i) / "result.json"
                    if not file.is_file():
                        raise ValueError("Missing registered untreated trial")
                proto = {
                    "id": gid,
                    "spec_sha256": digest(path),
                    "config_sha256": cfg[0],
                    "repeat": i,
                }
                if not file.exists() and (arm != "reference" or a.extend_unsettled):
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
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--extend-unsettled", type=Path)
    mode.add_argument("--anchor-control", type=Path)
    run(p.parse_args())
