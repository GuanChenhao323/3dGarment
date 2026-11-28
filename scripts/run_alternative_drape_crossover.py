"""Change only the target draft within each of four independently settled source drapes."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from native_drape_continuation import EditedBoxMesh, signature
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from trace_alternative_material_edges import distance, extract

STARTS = ("A1", "B1", "B2", "A2")


def trace(archive, records, edges, config):
    cached = {}
    cold = {k: extract(v, config, edges, cached, False) for k, v in archive.items()}
    endpoints = {
        k: extract(v, config, edges, cached, True)
        for k, v in records.items()
        if not v.get("failure")
    }
    output = []
    for start in STARTS:
        if (start, "A") not in endpoints or (start, "B") not in endpoints:
            continue
        other = "2" if start[1] == "1" else "1"
        for e in sorted(edges):
            features = {}
            for key in cold[start][e][0]:
                a, b = [cold[label + other][e][0][key] for label in "AB"]
                x, y = [endpoints[start, label][e][0][key] for label in "AB"]
                direction = (b - a).ravel()
                energy = float(direction @ direction)
                features[key] = {
                    "independent_cold_contrast": distance(a, b),
                    "same_start_contrast": distance(x, y),
                    "projection_on_independent_cold": float(
                        (y - x).ravel() @ direction / energy
                    )
                    if energy > 1e-12
                    else None,
                    "swapped_minus_correct": [
                        distance(x, b) - distance(x, a),
                        distance(y, a) - distance(y, b),
                    ],
                }
            output.append(
                {
                    "start": start,
                    "edge": list(e),
                    "features": features,
                    "targets": {label: endpoints[start, label][e][1] for label in "AB"},
                }
            )
    return output


def run(a):
    rows = json.loads((a.study / "selection.json").read_text())
    config = (
        signature(a.config),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    texture = signature(a.texture)
    for row in rows[: a.limit]:
        gid = row["id"]
        batch, body, sid = gid.split("__")
        case = a.study / sid
        archive = {
            k: json.loads((case / "simulations" / k / "result.json").read_text())
            for k in STARTS
        }
        for k, r in archive.items():
            protocol = r["protocol"]
            if (
                protocol["id"],
                protocol["arm"],
                protocol["config"],
                protocol["texture"],
            ) != (gid, k, config[0], texture):
                raise ValueError("Archived reference protocol differs")
        dest = a.out / a.mode / sid
        dest.mkdir(parents=True, exist_ok=True)
        if any(r.get("failure") for r in archive.values()):
            record_json(
                dest / "summary.json",
                {"id": gid, "failure": "incomplete native references"},
            )
            continue
        sources = {k: Path(r["drape"]["final_mesh"]) for k, r in archive.items()}
        if len({p.resolve() for p in sources.values()}) != 4:
            raise ValueError("Source drapes must be four separate runs")
        results = {}
        for start, path in sources.items():
            src = path.with_name(sid + "_specification.json")
            if signature(src) != archive[start]["protocol"]["spec"]:
                raise ValueError("Archived source specification differs")
            for label in "AB":
                spec = case / label / src.name
                if (
                    signature(spec) != archive[label + "1"]["protocol"]["spec"]
                    or signature(spec) != archive[label + "2"]["protocol"]["spec"]
                ):
                    raise ValueError("Reference repeats use different drafts")
                folder = dest / (start + "_to_" + label)
                folder.mkdir(exist_ok=True)
                protocol = {
                    "id": gid,
                    "arm": start + "_to_" + label,
                    "spec": signature(spec),
                    "config": config[0],
                    "texture": texture,
                    "mode": a.mode,
                    "source_spec": signature(src),
                    "source_state": signature(path),
                }
                saved = folder / "result.json"
                if saved.exists():
                    r = json.loads(saved.read_text())
                    if r["protocol"] != protocol:
                        raise ValueError("Crossover protocol differs")
                else:
                    if a.mode == "preflight":
                        mesh = EditedBoxMesh(spec, config[1], src)
                        try:
                            mesh.load()
                            xyz = mesh.verify(
                                path.with_name(sid + "_boxmesh.obj"), path
                            )
                        except ValueError as exc:
                            result = {"failure": str(exc)}
                        else:
                            if start[0] == label and not np.allclose(
                                mesh.source_mesh.vertices,
                                mesh.vertices,
                                rtol=0,
                                atol=1e-8,
                            ):
                                raise ValueError("Sham changed the rest state")
                            result = {
                                "particles": len(xyz),
                                "triangles": len(mesh.faces),
                            }
                    elif a.mode == "cold" and start[0] == label:
                        result = {
                            "drape": archive[start]["drape"],
                            "reused_unedited_cold": True,
                        }
                    else:
                        check = json.loads(
                            (
                                a.out / "preflight" / sid / folder.name / "result.json"
                            ).read_text()
                        )
                        if {**check["protocol"], "mode": a.mode} != protocol:
                            raise ValueError("Preflight provenance differs")
                        result = (
                            {"failure": check["failure"]}
                            if check.get("failure")
                            else compute(
                                spec,
                                a.dataset / batch / body / sid / (sid + "_sim.ply"),
                                folder,
                                a,
                                source_drape=path,
                                continue_drape=a.mode == "warm",
                            )
                        )
                    r = {"protocol": protocol, **result}
                    record_json(saved, r)
                results[start, label] = r
        summary = {
            "id": gid,
            "quality": {
                k + "->" + l: {
                    **{
                        f: r.get("drape", {}).get(f)
                        for f in ("static", "self_collisions", "body_collisions")
                    },
                    **({"failure": r["failure"]} if r.get("failure") else {}),
                }
                for (k, l), r in results.items()
            },
        }
        if a.mode != "preflight":
            e = json.loads((case / "edits.json").read_text())
            summary["material"] = trace(
                archive,
                results,
                {tuple(e["selected_edge"]), tuple(row["pair"]["global_best_edge"])},
                config,
            )
        record_json(dest / "summary.json", summary)
        print(sid, a.mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "out", "dataset", "config", "texture", "system-dir"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--mode", choices=("preflight", "warm", "cold"), required=True)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
