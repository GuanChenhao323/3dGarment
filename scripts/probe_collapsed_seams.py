"""Test a sub-millimetre reconstruction of straight edges collapsed by draft quantization."""

import argparse
import copy
import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import yaml
from evaluate_contextual_seam_lengths import selected_rows
from export_repair_spec import native_edges
from prepare_recovered_drapes import record_json


def reopen(spec, size_mm):
    candidate = copy.deepcopy(spec)
    mm = 1000 / spec["properties"]["units_in_meter"]
    changed = []
    for name, panel in candidate["pattern"]["panels"].items():
        xy = np.array(panel["vertices"], dtype=float)
        edges = panel["edges"]
        for i, e in enumerate(edges):
            a, b = e["endpoints"]
            if "curvature" in e or a == b or not np.array_equal(xy[a], xy[b]):
                continue
            prev = [f["endpoints"][0] for f in edges if f["endpoints"][1] == a]
            after = [f["endpoints"][1] for f in edges if f["endpoints"][0] == b]
            if len(prev) != 1 or len(after) != 1:
                continue
            sides = np.stack([xy[a] - xy[prev[0]], xy[after[0]] - xy[b]])
            norms = np.linalg.norm(sides, axis=1)
            if min(norms) <= 1e-10:
                continue
            direction = (sides / norms[:, None]).sum(axis=0)
            length = np.linalg.norm(direction)
            if length <= 1e-7:
                continue
            half = direction * (size_mm / (2 * mm * length))
            panel["vertices"][a] = (xy[a] - half).tolist()
            panel["vertices"][b] = (xy[b] + half).tolist()
            changed.append((name, i))
    return candidate, changed


def native_mesh(path, resolution):
    from pygarment.meshgen import boxmeshgen

    try:
        mesh = boxmeshgen.BoxMesh(str(path), resolution)
        mesh.load()
    except (
        Exception,
        boxmeshgen.PatternLoadingError,
        boxmeshgen.MultiStitchingError,
        boxmeshgen.StitchingError,
        boxmeshgen.DegenerateTrianglesError,
        boxmeshgen.NormError,
    ) as exc:
        last = traceback.extract_tb(exc.__traceback__)[-1]
        return {
            "success": False,
            "error": type(exc).__name__,
            "location": f"{Path(last.filename).name}:{last.lineno}",
            "detail": str(exc),
        }
    return {"success": True, "vertices": len(mesh.vertices), "faces": len(mesh.faces)}


def has_zero_line(geometry):
    for p in geometry["panels"]:
        verts = p["verts"]
        ends = p.get("ep", [(i, (i + 1) % len(verts)) for i in range(len(verts))])
        if any(
            e[0] == "line" and verts[a] == verts[b]
            for e, (a, b) in zip(p["edges"], ends, strict=True)
        ):
            return True
    return False


def run(a):
    from measure_secondary_gather_edit import decode
    from tempfile import TemporaryDirectory

    ids = set(json.loads(a.roster.read_text())["ids"])
    rows = selected_rows(a.records, None, ids)
    cases = [r for r in rows.values() if has_zero_line(json.loads(r["geometry_text"]))]
    a.out.mkdir(parents=True, exist_ok=True)
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    record_json(
        a.out / "selection.json",
        {
            "expected": len(ids),
            "cases": sorted(r["id"] for r in cases),
            "config": hashlib.sha256(a.config.read_bytes()).hexdigest(),
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    for r in cases:
        batch, body, sid = r["garment_id"].split("__")
        dest = a.out / (sid + ".json")
        if dest.exists():
            continue
        name = sid + "_specification.json"
        src = a.dataset / batch / body / sid / name
        original = json.loads(src.read_text())
        p, _ = decode(r["messages"][-1]["content"][0]["text"], r["geometry_text"])
        raw, _ = native_edges(original, p)
        result = {}
        with TemporaryDirectory(dir=a.out) as work:
            path = Path(work) / name
            for size in (0, 0.5, 0.2, 1.0):
                spec, changed = reopen(raw, size)
                path.write_text(json.dumps(spec))
                result[str(size)] = {"mesh": native_mesh(path, resolution), "edges": []}
                for pn, i in changed:
                    panel = spec["pattern"]["panels"][pn]
                    indices = panel["edges"][i]["endpoints"]
                    xy = np.asarray(panel["vertices"])[indices]
                    truth = np.asarray(original["pattern"]["panels"][pn]["vertices"])[
                        indices
                    ]
                    result[str(size)]["edges"].append(
                        {
                            "panel": pn,
                            "edge": i,
                            "endpoint_mae_mm": float(
                                np.linalg.norm(xy - truth, axis=1).mean() * 10
                            ),
                            "reference_length_mm": float(
                                np.linalg.norm(truth[1] - truth[0]) * 10
                            ),
                        }
                    )
        record_json(dest, {"id": r["id"], "arms": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("records", "roster", "dataset", "config", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
