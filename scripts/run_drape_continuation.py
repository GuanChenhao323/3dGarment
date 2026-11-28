"""Compare an edit from a settled drape with sham relaxation and a cold fixed-mesh control."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from native_drape_continuation import EditedBoxMesh, signature
from prepare_recovered_drapes import record_json
from run_paired_drape import compute


def run(a):
    ids = (a.study / "ids.txt").read_text().splitlines()
    if not 1 <= a.limit <= len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Unmatched garment roster")
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "ids.txt"
    roster = (a.study / "ids.txt").read_text()
    if manifest.exists() and manifest.read_text() != roster:
        raise ValueError("Different saved roster")
    if not manifest.exists():
        with manifest.open("x") as f:
            f.write(roster)
    ids = ids[: a.limit]
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    for gid in ids:
        batch, body, sid = gid.split("__")
        if body != "default_body":
            raise ValueError("Expected fixed mean body")
        for method in a.methods:
            srcroot = a.repeat if method == "repeat" else a.study / "simulations"
            arm = "reference" if method == "repeat" else method
            original = [
                json.loads((srcroot / sid / f"{arm}_{i}" / "result.json").read_text())
                for i in (0, 5)
            ]
            r0 = original[0]
            for delta, r in zip((0, 5), original, strict=True):
                if (
                    r["protocol"]["id"] != gid
                    or r["protocol"]["arm"] != f"{arm}_{delta}"
                    or r["protocol"]["config_sha256"] != signature(a.config)
                ):
                    raise ValueError("Different original simulation")
            if any(r.get("failure") for r in original):
                for delta, r in zip((0, 5), original, strict=True):
                    folder = (
                        a.out
                        / ("reference_repeat" if method == "repeat" else "simulations")
                        / sid
                        / f"{arm}_{delta}"
                    )
                    folder.mkdir(parents=True, exist_ok=True)
                    record_json(
                        folder / "result.json",
                        {**r, "failure": "missing_source_or_target"},
                    )
                continue
            source = Path(r0["drape"]["final_mesh"])
            src = source.with_name(sid + "_specification.json")
            if signature(src) != r0["protocol"]["spec_sha256"]:
                raise ValueError("Source drape spec differs")
            for delta, r in zip((0, 5), original, strict=True):
                spec = Path(r["drape"]["final_mesh"]).with_name(src.name)
                if signature(spec) != r["protocol"]["spec_sha256"]:
                    raise ValueError("Target spec differs")
                folder = (
                    a.out
                    / ("reference_repeat" if method == "repeat" else "simulations")
                    / sid
                    / f"{arm}_{delta}"
                )
                folder.mkdir(parents=True, exist_ok=True)
                protocol = {
                    **r["protocol"],
                    "source_spec": signature(src),
                    "source_state": signature(source),
                    "mode": a.mode,
                }
                path = folder / "result.json"
                if path.exists():
                    saved = json.loads(path.read_text())
                    if saved["protocol"] != protocol:
                        raise ValueError("Different saved continuation")
                    continue
                if a.mode == "preflight":
                    mesh = EditedBoxMesh(spec, resolution, src)
                    mesh.load()
                    xyz = mesh.verify(source.with_name(sid + "_boxmesh.obj"), source)
                    if not delta and not np.allclose(
                        mesh.source_mesh.vertices, mesh.vertices, atol=1e-8, rtol=0
                    ):
                        raise ValueError("Sham changed the material rest mesh")
                    result = {
                        "particles": len(xyz),
                        "triangles": len(mesh.faces),
                        "remapped_panels": mesh.panel_quality,
                    }
                elif a.mode == "cold" and delta == 0:
                    result = {"drape": r0["drape"], "reused_original_zero": True}
                elif delta == 5 and signature(spec) == signature(src):
                    sham = json.loads(
                        (folder.parent / f"{arm}_0" / "result.json").read_text()
                    )
                    result = {
                        k: v for k, v in sham.items() if k not in ("export", "protocol")
                    }
                    result["same_geometry_as"] = f"{arm}_0"
                else:
                    result = compute(
                        spec,
                        a.dataset / batch / body / sid / (sid + "_sim.ply"),
                        folder,
                        a,
                        source_drape=source,
                        continue_drape=a.mode == "warm",
                    )
                record_json(
                    path,
                    {
                        **result,
                        "protocol": protocol,
                        "export": r["export"],
                        "source_quality": {
                            k: r0["drape"][k]
                            for k in ("static", "self_collisions", "body_collisions")
                        },
                    },
                )
                print(gid, method, delta, result.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "repeat", "dataset", "config", "texture", "system-dir", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int, default=1)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=("reference", "repeat", "model_localized", "length_localized"),
        default=["reference", "repeat", "model_localized", "length_localized"],
    )
    p.add_argument("--mode", choices=("preflight", "cold", "warm"), required=True)
    a = p.parse_args()
    run(a)
