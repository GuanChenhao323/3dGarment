"""Replay fixed three-bit cuff records on the earlier broad and sparse validation garments."""

import argparse
import csv
import json
from itertools import islice
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import yaml
from assemble_bilateral_disagreements import received
from assets.bodies.body_params import BodyParameters
from cuff_receipt_response import (
    latent_record,
    packet,
    read_width,
    unwrap_width,
    width_level,
    width_only_record,
)
from edit_repaired_cuff_fullness import circumference, joints, redraft_spec
from grade_after_bilateral_repair import band_edge_estimate, edit, repair_first
from native_routing_edits import apply_moves, changed_geometry
from repair_received_cuff_ring import model_width
from test_cuff_wrist_memory import dimensions
from test_frozen_seam_memory import parsed, sha
from test_seams_after_coordinate_repair import manifests

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import text_to_pattern

CHANGES = (0.925, 0.975, 1.05)
SIDES = ("left", "right")
METHODS = (
    "eight_edges",
    "two_predicted",
    "floor_response",
    "dual_response",
    "width_only",
)


def error_rows(message, changes=CHANGES):
    for change in changes:
        for side in SIDES:
            yield {"change": change, "side": side, "failure": message}


def case(clean, damaged, pred, dataset, tmp, native_grade=False, latent=False):
    rid = clean["id"]
    parts = rid.split(":")[0].split("__")
    sid = parts[-1]
    folder = dataset.joinpath(*parts)
    body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
    wrist = body["wrist"] * 10
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    factor = design["sleeve"]["cuff"]["top_ruffle"]
    source = redraft_spec(sid, body, design, 1.0)
    source_width = dimensions(source)[1]
    allowed = factor["range"][0] <= factor["v"] * 0.9 <= factor["range"][1]
    records = {"width_only": width_only_record(rid, wrist, source)}
    if latent:
        records["latent"] = latent_record(
            rid,
            wrist,
            source,
            probe_allowed=allowed,
            calibrate=lambda: redraft_spec(sid, body, design, 0.9),
        )
    for method in ("floor_response", "dual_response"):
        records[method] = packet(
            rid,
            wrist,
            source,
            probe_allowed=allowed,
            bits=2,
            calibrate=lambda: redraft_spec(sid, body, design, 0.9),
            use_residue=method == "dual_response",
        )
    floor = records["dual_response"][0] < 0x8C
    if floor and records["dual_response"] != records["floor_response"]:
        raise ValueError("Active records did not agree")
    try:
        _, receipt = received(
            json.loads((folder / (sid + "_specification.json")).read_bytes()),
            source,
            clean,
            damaged,
        )
    except ValueError as exc:
        yield from error_rows(str(exc))
        return
    raw = text_to_pattern("{}", geometry_text=damaged["geometry_text"])[0]
    groups = {side: joints(raw, side) for side in SIDES}
    observed = band_edge_estimate(raw, groups.values())
    if observed is None:
        raise ValueError("Registered cuff does not supply eight band edges")
    model = parsed(pred)
    predicted = [model_width(raw, top, model) for top, _ in groups.values()]
    estimates = {
        "eight_edges": observed,
        "two_predicted": (median(predicted) if None not in predicted else None),
    }
    repaired = {}
    native = {}
    for name, estimate in estimates.items():
        cut = raw
        for top, bottom in groups.values():
            cut, _ = repair_first(cut, top, bottom, wrist, estimate, name)
        repaired[name] = cut
        if native_grade:
            spec, _ = apply_moves(receipt, raw, cut)
            native[name] = spec, load_garmentcode(spec)
    for c in CHANGES:
        if not factor["range"][0] <= factor["v"] * c <= factor["range"][1]:
            yield from error_rows("outside_native_range", (c,))
            continue
        goal = load_garmentcode(redraft_spec(sid, body, design, c))
        out = {}
        for side in SIDES:
            truth = circumference(goal, joints(goal, side)[0], 1)
            out[side] = {
                "change": c,
                "side": side,
                "failure": "",
                "floor": int(floor),
                "error_estimate_mm": observed - source_width,
                "true_width_mm": truth,
            }
        for method in (*METHODS, "latent") if latent else METHODS:
            start = method if method in repaired else "eight_edges"
            cut = native[start][1] if native_grade else repaired[start]
            target = (
                read_width(records[method], damaged["id"], wrist, c, observed)
                if method in records
                else None
            )
            requested = {}
            for side, (top, bottom) in groups.items():
                w = (
                    target
                    if target is not None
                    else max(wrist, circumference(repaired[start], top, 1) / c)
                )
                requested[side] = w
                if native_grade:
                    top, bottom = joints(cut, side)
                cut, reason = edit(cut, top, bottom, w)
                out[side][method + "_refusal"] = reason
            if native_grade:
                spec, _ = changed_geometry(native[start][0], cut)
            else:
                spec, _ = apply_moves(receipt, raw, cut)
            path = tmp / "export.json"
            path.write_text(json.dumps(spec, allow_nan=False))
            exported = load_garmentcode(json.loads(path.read_bytes()))
            path.unlink()
            for side in SIDES:
                w = circumference(exported, joints(exported, side)[0], 1)
                if (
                    native_grade
                    and not out[side][method + "_refusal"]
                    and abs(w - requested[side]) > 1e-5
                ):
                    raise ValueError("Reopened native grade missed its requested width")
                out[side][method] = abs(w - out[side]["true_width_mm"])
        for row in out.values():
            for levels in (4, 8):
                z = width_level(source_width)
                dec = unwrap_width(z % levels, levels, observed)
                row["wrong_period_" + str(levels)] = int(width_level(dec) != z)
            yield row


def run(a):
    with a.roster.open() as f:
        selected = {
            int(r["position"]) for r in csv.DictReader(f) if r["included"] == "1"
        }
    if len(selected) != 52:
        raise ValueError("Expected 52 registered symmetric cuff designs")
    other = {
        rid.split(":")[0]
        for rid in json.loads((a.fresh / "protocol.json").read_bytes())["ids"]
    }
    a.out.mkdir(exist_ok=False, parents=True)
    methods = (*METHODS, "latent") if a.latent else METHODS
    fields = [
        "view",
        "position",
        "change",
        "side",
        "failure",
        "floor",
        "error_estimate_mm",
        "true_width_mm",
        "wrong_period_4",
        "wrong_period_8",
        *methods,
        *(m + "_refusal" for m in methods),
    ]
    (a.out / "protocol.json").write_text(
        json.dumps(
            {
                "roster": sha(a.roster),
                "fresh": sha(a.fresh / "protocol.json"),
                "changes": CHANGES,
                "native_grade": a.native_grade,
                "latent": a.latent,
                "script": sha(Path(__file__)),
                "codec": sha(Path(__file__).with_name("cuff_receipt_response.py")),
            }
        )
    )
    with (a.out / "cases.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for view in ("broad", "original"):
            ids, predictions, paths = manifests(a.root, None, view)
            if {rid.split(":")[0] for rid in ids} & other:
                raise ValueError("Validation and method-development IDs overlap")
            with paths[0].open() as fc, paths[1].open() as fd:
                rows = zip(
                    ids,
                    predictions,
                    islice(map(json.loads, fc), len(ids)),
                    islice(map(json.loads, fd), len(ids)),
                    strict=True,
                )
                for pos, (rid, pred, clean, damage) in enumerate(rows, 1):
                    if pos not in selected:
                        continue
                    if not rid == clean["id"] == damage["id"]:
                        raise ValueError("Frozen input mismatch")
                    with TemporaryDirectory(dir=a.out) as tmp:
                        for row in case(
                            clean,
                            damage,
                            pred,
                            a.data,
                            Path(tmp),
                            a.native_grade,
                            a.latent,
                        ):
                            writer.writerow({"view": view, "position": pos, **row})
                    stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fresh", "roster", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--native-grade", action="store_true")
    p.add_argument("--latent", action="store_true")
    run(p.parse_args())
