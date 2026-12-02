"""Read one marked underarm seam on the draped target and execute the predicted edit."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
import yaml
from edit_matched_cap_intents import read
from fit_whole_sleeve_opening import opening
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from native_stitch_indices import load_indexed_native
from trace_draped_seams import labeled_curves, read_obj


def underarm_key(spec, arm):
    pat, _ = load_indexed_native(spec)
    name = "right_sleeve_f"
    panel = pat.panels[name]
    fit = opening(pat, name, {"right_ftorso", "right_btorso"}, arm)
    if fit is None:
        raise ValueError("Unsupported incoming sleeve")
    edges = [
        idx
        for idx, ends in enumerate(panel.endpoints)
        if fit["near"] in ends and idx not in fit["edges"]
    ]
    if len(edges) != 1 or fit["partners"][edges[0]][0] != "right_sleeve_b":
        raise ValueError("Underarm seam not uniquely connected")
    idx = edges[0]
    return (name, len(panel.edges) - 1 - idx if panel.meta.get("reversed") else idx)


def locate(spec, key):
    matches = []
    for i, stitch in enumerate(spec["pattern"]["stitches"]):
        refs = {(e["panel"], e["edge"]) for e in stitch if isinstance(e, dict)}
        if key in refs and any(p == "right_sleeve_b" for p, _ in refs):
            matches.append(i)
    if len(matches) != 1:
        raise ValueError("Marked stitch missing or ambiguous")
    return matches[0]


def outer_key(spec, underarm):
    """Longest other longitudinal stitch joining the two right sleeve pieces."""
    pat, indexed = load_indexed_native(spec)
    candidates = []
    for stitch in indexed.values():
        if {stitch.a[0], stitch.b[0]} != {"right_sleeve_f", "right_sleeve_b"}:
            continue
        ref = next(r for r in (stitch.a, stitch.b) if r[0] == underarm[0])
        panel = pat.panels[ref[0]]
        index = len(panel.edges) - 1 - ref[1] if panel.meta.get("reversed") else ref[1]
        key = (ref[0], index)
        if key != underarm:
            candidates.append((pat.edge(ref).length(), key))
    if not candidates:
        raise ValueError("No other longitudinal seam on the right sleeve")
    return max(candidates)[1]


def tape(folder, sid, key, repeat, stamp, expected_mesh):
    result = read(folder / str(repeat) / "result.json")
    if any(result["protocol"].get(k) != v for k, v in stamp.items()):
        raise ValueError("Changed drape registration")
    if result.get("failure"):
        return None
    path = Path(result["drape"]["final_mesh"])
    if expected_mesh and digest(path) != expected_mesh:
        raise ValueError("Unexpected endpoint mesh")
    index = locate(read(folder / (sid + "_specification.json")), key)
    label = f"stitch_{index}"
    labels = path.with_name(sid + "_sim_segmentation.txt").read_text().splitlines()
    if not any(label in line.split(",") for line in labels):
        return None
    verts, faces = read_obj(path)
    lines = [label if label in line.split(",") else "" for line in labels]
    curve = labeled_curves(verts, faces, None, lines).get(index)
    if curve is None or np.array_equal(curve[0], curve[-1]):
        return None
    return float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())


def infer(value, low, high):
    if None in (value, low, high) or abs(high - low) < 1e-6:
        return None
    return 1 + 0.2 * float(np.clip((value - low) / (high - low), 0, 1))


def case(a, gid, views, entries):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    suffix = sid + "_specification.json"
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    incoming = read(a.references / sid / "gather" / suffix)
    key = underarm_key(incoming, arm)
    if a.seam == "outer":
        key = outer_key(incoming, key)
    _, grade = file_functions(a, gid)
    flat, draped = [], []
    for action in ("repair", "keep"):
        parent = a.root / "candidates" / sid / action
        spec = read(parent / suffix)
        pat, indexed = load_indexed_native(spec)
        stitch = indexed[locate(spec, key)]
        edge = next(ref for ref in (stitch.a, stitch.b) if ref[0] == key[0])
        flat.append(float(pat.edge(edge).length()))
        lengths = [
            tape(
                parent,
                sid,
                key,
                i,
                {
                    "id": gid,
                    "repeat": i,
                    "spec_sha256": digest(parent / suffix),
                    "config_sha256": a.config_sha,
                },
                views[action + str(i)]["mesh"],
            )
            for i in range(2)
        ]
        draped.append(None if None in lengths else mean(lengths))
    for row in entries:
        ratio, i = float(row["ratio"]), int(row["repeat"])
        if ratio in (1.0, 1.2):
            action = "plain" if ratio == 1.0 else "gather"
            parent = a.references / sid / action
            stamp = {
                "id": gid,
                "repeat": i,
                "spec_sha256": digest(parent / suffix),
                "config_sha256": a.config_sha,
            }
            mesh = views[action + str(i)]["mesh"]
        else:
            parent = a.fields / "targets" / sid / f"{ratio:.2f}"
            stamp = {
                "id": gid,
                "repeat": i,
                "ratio": ratio,
                "spec": digest(parent / suffix),
                "config": a.config_sha,
                "texture": a.texture_sha,
            }
            mesh = None
        length = tape(parent, sid, key, i, stamp, mesh)
        reading = None if length is None else 5 * int(np.floor(length / 5 + 0.5))
        out = {
            k: row[k]
            for k in (
                "cohort",
                "design",
                "ratio",
                "repeat",
                "accepted",
                "reopened_joint",
            )
        }
        out.update(length_mm=length, tape_mm=reading)
        if a.endpoint_holdout:
            out.update(
                constant_joint=grade(1.1, ratio)[1],
                supplied_joint=grade(ratio, ratio)[1],
            )
        for name, ends in (("flat", flat), ("draped", draped)):
            value = infer(reading, *ends)
            error, joint = grade(value, ratio) if value is not None else (None, 0)
            out.update(
                {
                    f"{name}_low_mm": ends[0],
                    f"{name}_high_mm": ends[1],
                    f"{name}_choice": value,
                    f"{name}_error_mm": error,
                    f"{name}_joint": joint,
                }
            )
        yield out


def run(a):
    a.references = a.root / "references"
    a.config_sha, a.texture_sha = digest(a.config), digest(a.texture)
    roster = a.root / "images/summary.json"
    views = read(roster)
    with a.evidence.open() as f:
        data = list(csv.DictReader(f))
    used = set()
    for cohort, folder in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
    ):
        a.fields = a.root / folder
        p = read(a.fields / "protocol.json")
        if (p["images"], p["config"], p["texture"]) != (
            digest(roster),
            a.config_sha,
            a.texture_sha,
        ):
            raise ValueError("Target protocol changed")
        for rank, gid in enumerate(p["cases"], 1):
            if gid in used:
                raise ValueError("Overlapping design groups")
            used.add(gid)
            if a.endpoint_holdout:
                continue
            entries = [
                r for r in data if r["cohort"] == cohort and int(r["design"]) == rank
            ]
            if {(float(r["ratio"]), int(r["repeat"])) for r in entries} != {
                (v, i) for v in (1.0, 1.05, 1.1, 1.15, 1.2) for i in range(2)
            } or len(entries) != 10:
                raise ValueError("Unpaired review roster")
            yield from case(a, gid, views[gid]["renders"], entries)
    if a.endpoint_holdout:
        remaining = sorted(set(views) - used)
        if len(used) != 8 or len(remaining) != 4:
            raise ValueError("Changed held-out endpoint roster")
        for rank, gid in enumerate(remaining, 1):
            entries = [
                {
                    "cohort": "remaining",
                    "design": rank,
                    "ratio": r,
                    "repeat": i,
                    "accepted": "",
                    "reopened_joint": "",
                }
                for r in (1.0, 1.2)
                for i in range(2)
            ]
            yield from case(a, gid, views[gid]["renders"], entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dataset", "config", "texture", "evidence", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--seam", choices=("underarm", "outer"), default="underarm")
    parser.add_argument("--endpoint-holdout", action="store_true")
    args = parser.parse_args()
    rows = list(run(args))
    if len(rows) != (16 if args.endpoint_holdout else 80):
        raise ValueError("Incomplete cohorts")
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
