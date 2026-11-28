"""Separate repeat variation in native mesh construction from variation after the rest mesh."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from trace_draped_seams import read_obj


def digest(path):
    with path.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


def device(folder):
    path = folder / "solver.log"
    if not path.exists():
        return None
    matches = re.findall(r"Native backend ([^,\n]+),", path.read_text(errors="replace"))
    return matches[-1] if matches else None


def compare(gid, arm, a):
    sid = gid.split("__")[-1]
    folders = (a.study / "simulations" / sid / arm, a.repeat / sid / arm)
    data = [json.loads((f / "result.json").read_text()) for f in folders]
    x, y = data
    if x["protocol"] != y["protocol"] or (
        x["protocol"]["id"],
        x["protocol"]["arm"],
    ) != (gid, arm):
        raise ValueError("Different repeat inputs")
    if x.get("failure") or y.get("failure"):
        return {"failure": [x.get("failure"), y.get("failure")]}
    f0, f1 = [Path(r["drape"]["final_mesh"]).resolve() for r in data]
    if f0 == f1:
        raise ValueError("Expected independently simulated outputs")
    dirs = (f0.parent, f1.parent)
    rest = [read_obj(p / (sid + "_boxmesh.obj")) for p in dirs]
    same_faces = np.array_equal(rest[0][1], rest[1][1])
    same_vertices = np.array_equal(rest[0][0], rest[1][0])
    files = [{p.name: p for p in d.iterdir() if p.is_file()} for d in dirs]
    common = sorted(set(files[0]) & set(files[1]))
    mechanics = [
        name
        for name in common
        if name.endswith(
            (
                "_sim_segmentation.txt",
                "_vertex_labels.yaml",
                "_orig_lens.pickle",
                "_orig_lens.pkl",
                "_specification.json",
            )
        )
    ]
    if not any("orig_lens" in s for s in mechanics):
        raise ValueError("Missing native rest-length input")
    same = {
        s[len(sid) + 1 :]: digest(files[0][s]) == digest(files[1][s]) for s in mechanics
    }
    platforms = [device(f) for f in folders]
    keys = ("static", "frame", "self_collisions", "body_collisions")
    return {
        "rest_vertices_equal": same_vertices,
        "rest_faces_equal": same_faces,
        "rest_vertex_count": [len(r[0]) for r in rest],
        "same_files": same,
        "same_device": platforms[0] == platforms[1] if all(platforms) else None,
        "runs": [{k: r["drape"][k] for k in keys} for r in data],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "repeat", "response", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    ids = (a.study / "ids.txt").read_text().splitlines()
    source = json.loads(a.response.read_text())["cases"]
    if len(set(ids)) != 12 or ids != [r["id"] for r in source]:
        raise ValueError("Unexpected prospective edit roster")
    rows = []
    for r in source:
        rows.append(
            {
                "id": r["id"],
                "response_difference_mm": r.get("response_repeat_difference_mm"),
                "conditions": {
                    str(n): compare(r["id"], "reference_" + str(n), a) for n in (0, 5)
                },
            }
        )
    with a.out.open("x") as out:
        json.dump(rows, out, indent=2)


if __name__ == "__main__":
    main()
