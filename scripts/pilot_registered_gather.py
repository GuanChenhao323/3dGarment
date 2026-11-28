"""Intervene on material allocation in a program-declared gather with identical cut geometry."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from trace_draped_seams import directed, extract_curves


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(a):
    from pygarment.meshgen.boxmeshgen import BoxMesh

    roster = (a.study / "ids.txt").read_text().splitlines()
    cases = json.loads((a.study / "metrics.json").read_text())["cases"]
    if [r["id"] for r in cases] != roster or len(set(roster)) != 36:
        raise ValueError("Expected original 36-garment cohort")
    excluded = [json.loads(p.read_text())["id"] for p in a.exclude_selection]
    if len(set(excluded)) != len(excluded) or not set(excluded) <= set(roster):
        raise ValueError("Excluded garments must be distinct members of the same roster")
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    for row in cases:
        gid = row["id"]
        if gid in excluded:
            continue
        batch, body, sid = gid.split("__")
        folder = a.dataset / batch / body / sid
        spec = folder / (sid + "_specification.json")
        eligible = sorted(
            s["native_stitch"]
            for s in row["seams"]
            if s["group"] == "initially_passing_gather"
        )
        if not eligible:
            continue
        probe = BoxMesh(str(spec), resolution)
        probe.load_panels()
        for i in eligible:
            s = probe.stitches[i]
            lengths = np.array(
                [
                    probe.panels[s.panel_1].edges[s.edge_1].curve.length(),
                    probe.panels[s.panel_2].edges[s.edge_2].curve.length(),
                ]
            )
            if min(lengths) <= 0 or max(lengths) / min(lengths) < 1.05:
                continue
            slopes = 0.25 * min(lengths) / lengths
            uniform = np.array([[0.25, 0.25], [0.75, 0.75]])
            middle = np.stack([slopes, 1 - slopes])
            spans = [
                np.diff(np.vstack(([0, 0], marks, [1, 1])), axis=0) * lengths
                for marks in (uniform, middle)
            ]
            n = (
                np.ceil(np.maximum(*spans).max(axis=1) / resolution - 1e-10)
                .astype(int)
                .tolist()
            )
            labels = {}
            for name, marks in (("uniform", uniform), ("central", middle)):
                p = a.out / (name + ".json")
                record_json(p, {str(i): {"marks": marks.tolist(), "intervals": n}})
                labels[name] = digest(p)
            info = {
                "id": gid,
                "native_stitch": i,
                "edge_lengths_mm": (10 * lengths).tolist(),
                "intervals": n,
                "condition_sha256": labels,
                "spec_sha256": digest(spec),
                "config_sha256": digest(a.config),
                "texture_sha256": digest(a.texture),
            }
            if excluded:
                info["excluded_ids"] = excluded
            record_json(a.out / "selection.json", info)
            return info, spec, folder / (sid + "_sim.ply")
    raise ValueError("No initially passing gather with at least five percent excess")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "dataset", "config", "texture", "system-dir", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--exclude-selection", type=Path, action="append", default=[])
    a = p.parse_args()
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    info, spec, reference = select(a)
    if a.prepare_only:
        return
    sid = info["id"].split("__")[-1]
    curves, outcomes = {}, {}
    for label in ("uniform_1", "central_1", "central_2", "uniform_2"):
        mode = label.split("_")[0]
        work = a.out / label
        work.mkdir(exist_ok=True)
        path = work / "result.json"
        inputs = {
            "label": label,
            "spec": info["spec_sha256"],
            "config": info["config_sha256"],
            "marks": info["condition_sha256"][mode],
            "texture": info["texture_sha256"],
        }
        if path.exists():
            result = json.loads(path.read_text())
            if result["inputs"] != inputs:
                raise ValueError("Previously evaluated intervention differs")
        else:
            result = compute(
                spec, reference, work, a, registration=a.out / (mode + ".json")
            )
            record_json(path, {**result, "inputs": inputs})
        if result.get("failure"):
            outcomes[label] = {"failure": result["failure"]}
            continue
        drape = result["drape"]
        mesh = Path(drape["final_mesh"]).resolve()
        if not mesh.is_relative_to(work):
            raise ValueError("Expected independent output mesh")
        curves[label] = extract_curves(mesh.parent, sid).get(info["native_stitch"])
        outcomes[label] = {
            k: drape[k] for k in ("static", "self_collisions", "body_collisions")
        }
    comparisons = {}
    for x, y in (
        ("uniform_1", "uniform_2"),
        ("central_1", "central_2"),
        ("central_1", "uniform_1"),
        ("central_2", "uniform_2"),
        ("central_1", "uniform_2"),
        ("central_2", "uniform_1"),
    ):
        c, d = curves.get(x), curves.get(y)
        comparisons[x + "_vs_" + y] = (
            None
            if c is None or d is None
            else (directed(c, d)["mean_mm"] + directed(d, c)["mean_mm"]) / 2
        )
    record_json(
        a.out / "summary.json",
        {
            "selection": info,
            "outcomes": outcomes,
            "symmetric_seam_distance_mm": comparisons,
        },
    )


if __name__ == "__main__":
    main()
