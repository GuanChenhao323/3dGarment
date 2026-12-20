"""Locate the first observed crossing directly in frozen cloth meshes."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from audit_assembly_openings import METHODS, REF, archived, location
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from diagnose_assembly_stages import nonlocal_hits
from direct_gather_mode import finish
from discordant_assembly import prepare
from discordant_references import HEIGHT
from discordant_seams import SOURCE
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import build_constraints, gravity_scale_at

PLAN = Path("docs/assembly-crossings.md")
SAVED = (*range(0, 240, 10), 239)


def stage(frame):
    if frame is None:
        return "never"
    if frame == -1:
        return "initial"
    if frame not in SAVED:
        raise ValueError("Unknown frame")
    if frame < 40:
        return "weightless"
    return "ramp" if frame < 60 else "full"


def counts(hits, faces, nodes, panel, seam):
    hits = np.asarray(hits, dtype=int).reshape(-1, 2)
    remote = hits[nonlocal_hits(faces, nodes, hits)]
    ids = panel[faces[remote, 0]]
    same = int((ids[:, 0] == ids[:, 1]).sum())
    near = int(seam[faces[remote]].any(axis=(1, 2)).sum())
    pairs = {tuple(sorted(p)) for p in remote.tolist()}
    if len(pairs) != len(remote):
        raise ValueError("Duplicate intersection")
    return {
        "raw": len(hits),
        "remote": len(remote),
        "same": same,
        "across": len(remote) - same,
        "seam": near,
        "other": len(remote) - near,
    }, pairs


def detect(x, faces):
    from igl.copyleft.cgal import remesh_self_intersections

    return remesh_self_intersections(
        np.ascontiguousarray(x, dtype=float),
        np.ascontiguousarray(faces, dtype=np.int32),
        detect_only=True,
    )[2]


def inspect(folder, obj, cfg, previous):
    path = folder / "pattern.npz"
    checksum = digest(path)
    if checksum != read(folder / "audit.json")["xpbd"]["sha256"]:
        raise ValueError("Invalid trajectory")
    mesh = mesh_pattern(obj, 25, use_triangle=True)
    mesh.x = place_metadata(mesh, obj)
    node = build_constraints(mesh, cfg).node
    seam = np.zeros(len(node), bool)
    for pairs in mesh.seam_pairs:
        seam[np.asarray(pairs).ravel()] = True
    panel = mesh.vertex_panel
    if not (panel[mesh.faces] == panel[mesh.faces[:, 0], None]).all():
        raise ValueError("Triangle crosses cut panels")
    with np.load(path, allow_pickle=False) as z:
        for k, v in (
            ("rest", mesh.rest_2d),
            ("vertex_panel", panel),
            ("start", mesh.x),
            ("faces", mesh.faces),
            ("frames", SAVED),
        ):
            np.testing.assert_array_equal(z[k], v)
        hist = z["history"]
        final = z["final"]
        np.testing.assert_array_equal(hist[-1], final.astype(hist.dtype))
        if len(hist) != len(SAVED) or not np.isfinite(hist).all():
            raise ValueError("Frames missing")
    states = []
    early = set()
    first = None
    for f, x in zip((-1, *SAVED), (mesh.x, *hist[:-1], final), strict=True):
        v, pairs = counts(detect(x, mesh.faces), mesh.faces, node, panel, seam)
        if f in (-1, 0, 40, 60, 239):
            prefix = "start" if f == -1 else f"f{f}"
            if any(
                previous[prefix + "_" + k] != v[k] for k in ("raw", "remote", "same")
            ):
                raise ValueError("Inconsistent with stored CGAL counts")
        if f == -1:
            start = pairs
        if f <= 30:
            early.update(pairs)
        if pairs and first is None:
            first = f
        states.append({"frame": f, **v})
    return {
        "sha256": checksum,
        "states": states,
        "first": first,
        "stage": stage(first),
        "start_final": len(start & pairs),
        "early_final": len(early & pairs),
    }


def tables(rows):
    onset = []
    frames = []
    if len(rows) != 7:
        raise ValueError("Incomplete cohort")
    for arm in METHODS:
        t = [v[arm] for v in rows]
        stages = [v["stage"] for v in t]
        last = [v["states"][-1]["remote"] for v in t]
        onset.append(
            {
                "method": arm,
                "n": len(t),
                **{
                    s: stages.count(s)
                    for s in ("initial", "weightless", "ramp", "full", "never")
                },
                "initial_and_last": sum(v["start_final"] > 0 for v in t),
                "early_and_last": sum(v["early_final"] > 0 for v in t),
                "final_pairs": sum(last),
                "also_at_start": sum(v["start_final"] for v in t),
                "also_by_thirty": sum(v["early_final"] for v in t),
            }
        )
        for z in zip(*(v["states"] for v in t), strict=True):
            f = z[0]["frame"]
            if any(v["frame"] != f for v in z):
                raise ValueError("Mixed frames")
            frames.append(
                {
                    "method": arm,
                    "frame": f,
                    "n": len(t),
                    **{
                        k: sum(v[k] > 0 for v in z)
                        for k in ("remote", "same", "across", "seam", "other")
                    },
                    "median_pairs": median(v["remote"] for v in z),
                }
            )
    r = next(v for v in onset if v["method"] == "source")
    return {
        "crossstage_onset.csv": onset,
        "crossstage_frames.csv": frames,
        "crossstage_gate.csv": [
            {
                "placement": int(r["initial"] >= 4),
                "sewing": int(r["weightless"] >= 4),
                "gravity": int(r["ramp"] + r["full"] >= 4),
            }
        ],
    }


def run(val, adr, refs, root, first, published):
    meta, cfg, pair = prepare(val, adr, refs, root)
    data = archived(root)
    if sorted(v["rank"] for v in data) != [i for i, k in meta["selected"]] or [
        v["rank"] for v in data if v["previous"]
    ] != [meta["example"]]:
        raise ValueError("Selection drift")
    if [gravity_scale_at(f, cfg) for f in (30, 40, 60)] != [0, 0.05, 1]:
        raise ValueError("Gravity drift")
    truth = load_sources(val, adr, refs)[-1]
    pairs = read(root / "discordant_assembly/outcomes.json")
    out = root / "assembly_crossings"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "study": meta,
        "plan": digest(PLAN),
        "archives": [SOURCE, HEIGHT, REF],
        "helpers": signature(
            (
                "audit_assembly_openings",
                "diagnose_assembly_stages",
                "discordant_references",
                "audit_assembly_height",
                "discordant_assembly",
                "paired8_transfer",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        prev, files = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != stamp or any(digest(out / k) != v for k, v in files.items()):
            raise ValueError("Prior records changed")
    rows = []
    for j, v in enumerate(data[:1] if first else data):
        i = v["rank"]
        if pairs[j]["rank"] != i or pairs[j]["previous"] != v["previous"]:
            raise ValueError("Inconsistent design")
        objs = {"source": reference(truth[i - 1])[0], **pair(i)}
        row = {"rank": i}
        for arm in METHODS:
            previous = v["state"] if arm == "source" else pairs[j][arm]
            row[arm] = inspect(
                location(root, j, v["previous"], arm), objs[arm], cfg, previous
            )
        rows.append(row)
        print("Checked triplets", j + 1, flush=True)
    path = out / ("pilot.json" if first else "results.json")
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows)
    if published:
        if read(path) != rows:
            raise ValueError("Failed replay")
    else:
        record_json(path, rows)
        finish(out, "first" if first else "all", {path.name: digest(path)}, extra)
    for k, values in extra.items():
        f = out / "all" / k
        if (
            f.read_bytes() != render(values)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Wrong table")
        print(k, digest(f))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
