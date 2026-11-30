"""Follow the paired bilateral cuff grades through the native initial sewing mesh."""

import argparse
import csv
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_routed_seam_memory import assemble, distances
from assets.bodies.body_params import BodyParameters
from compare_visible_repairs import pair
from edit_repaired_cuff_fullness import (
    apply_width,
    circumference,
    cuff_roster,
    joints,
    ratio_estimates,
    received_cuts,
    redraft_spec,
)
from native_routing_edits import apply_moves, test_receipt
from native_stitch_indices import load_indexed_native
from test_frozen_seam_memory import parsed
from test_seams_after_coordinate_repair import manifests


def sew(spec, workspace, scale):
    path = workspace / "case_specification.json"
    path.write_text(json.dumps(spec, allow_nan=False))
    surface, curves = assemble(path, scale)
    pattern, indexed = load_indexed_native(spec)
    refs = {i: pair(s.a, s.b) for i, s in indexed.items()}
    if len(set(refs.values())) != len(refs):
        raise ValueError("Nonunique native stitch identities")
    return (
        surface,
        {refs[i]: line for i, line in curves.items() if i in refs},
    ), pattern


def compare(query, goal, upper, lower):
    (mesh, actual), (target, desired) = query, goal
    groups = [[pair(a, b) for a, b in group] for group in (upper, lower)]
    keys = groups[0] + groups[1]
    d = distances(mesh, target[0], target[1], keys)
    row = {"surface_mm": d["release_surface_mm"]}
    for name, group in zip(("upper", "lower"), groups, strict=True):
        found = [d["curves"][k] for k in group if k in d["curves"]]
        row[name + "_matches"] = len(found)
        row[name + "_total"] = len(group)
        row[name + "_curve_mm"] = (
            np.mean(found) if found and len(found) == len(group) else ""
        )
    row["width_mae_mm"] = np.mean(
        [
            abs(
                circumference(actual, joints(actual, side)[0], 1)
                - circumference(desired, joints(desired, side)[0], 1)
            )
            for side in ("left", "right")
        ]
    )
    return row


def study(args):
    args.out.mkdir(parents=True, exist_ok=False)
    ranks = cuff_roster("broad", args.assembly)
    ids, preds, paths = manifests(args.root, None, "broad")
    with (
        paths[0].open() as fc,
        paths[1].open() as fd,
        (args.out / "paired.csv").open("x", newline="") as output,
    ):
        writer = None
        for i, (cr, dr) in enumerate(
            islice(zip(map(json.loads, fc), map(json.loads, fd)), max(ranks)), 1
        ):
            if i not in ranks:
                continue
            rid = ranks[i]
            if not ids[i - 1] == cr["id"] == dr["id"] == rid:
                raise ValueError("Mismatched assembly design")
            batch, shape, sid = rid.split(":")[0].split("__")
            folder = args.data / batch / shape / sid
            cfg = folder.parent / ("dataset_properties_" + shape + ".yaml")
            scale = yaml.safe_load(cfg.read_text())["sim"]["config"]["resolution_scale"]
            design = yaml.safe_load(
                (folder / (sid + "_design_params.yaml")).read_text()
            )["design"]
            body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
            source = json.loads((folder / (sid + "_specification.json")).read_text())
            receipt = test_receipt(source, cr, dr, replay_harvest=True, all_curves=True)
            raw, cuts = received_cuts(
                cr, dr, preds[i - 1], rid, args.out, editors=("four",)
            )
            model = parsed(preds[i - 1])
            groups = [joints(raw, side) for side in ("left", "right")]
            upper, lower = [
                [ref for group in groups for ref in group[k]] for k in (0, 1)
            ]
            with TemporaryDirectory(dir=args.out) as tmp:
                workspace = Path(tmp)
                for c in (0.9, 1.1):
                    spec = redraft_spec(sid, body, design, c)
                    target = sew(spec, workspace, scale)
                    variants = [("native", "repeat", spec), ("raw", "no_edit", receipt)]
                    for repair, cut in cuts.items():
                        for rule in ("geometry", "model", "equal", "declared"):
                            changed = cut
                            for top, bottom in groups:
                                sizes = ratio_estimates(
                                    cut,
                                    top,
                                    model,
                                    design["sleeve"]["cuff"]["top_ruffle"]["v"],
                                )
                                width = max(
                                    10 * body["wrist"],
                                    circumference(cut, top, 0) / (c * sizes[rule]),
                                )
                                changed = apply_width(changed, top, bottom, width)
                            variants.append(
                                (repair, rule, apply_moves(receipt, raw, changed)[0])
                            )
                    cache = {}
                    for repair, rule, v in variants:
                        key = json.dumps(v, sort_keys=True)
                        if key not in cache:
                            try:
                                cache[key] = compare(
                                    sew(v, workspace, scale), target, upper, lower
                                )
                            except Exception as exc:  # noqa: BLE001 -- retain every native assembly failure
                                cache[key] = {
                                    "failure": type(exc).__name__ + ": " + str(exc)
                                }
                        row = {
                            "position": i,
                            "change": c,
                            "repair": repair,
                            "rule": rule,
                            "failure": "",
                            **cache[key],
                        }
                        if writer is None:
                            fields = [
                                "position",
                                "change",
                                "repair",
                                "rule",
                                "failure",
                                "surface_mm",
                                "upper_matches",
                                "upper_total",
                                "upper_curve_mm",
                                "lower_matches",
                                "lower_total",
                                "lower_curve_mm",
                                "width_mae_mm",
                            ]
                            writer = csv.DictWriter(output, fields)
                            writer.writeheader()
                        writer.writerow(row)
                        output.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("root", "assembly", "data", "out"):
        p.add_argument(f, type=Path)
    study(p.parse_args())
