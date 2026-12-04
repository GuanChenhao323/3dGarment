"""Test a native panel-origin update after an independent sleeve-length edit."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from apply_sleeve_record import apply, encode, infer_current, leaves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_sleeve_record_after_length_edit import translated_anchor_mm
from test_sleeve_records_without_current_settings import mixed_receipt

from sewable.core.pattern import load_garmentcode, panel_point_3d
from sewable.core.sleeve_record import unpack_sleeves


def move_origins(receipt, before, after):
    out = deepcopy(receipt)
    docs = (out, before, after)
    if len({d["properties"]["units_in_meter"] for d in docs}) != 1:
        raise ValueError("Different native length units")
    panels, start, end = (d["pattern"]["panels"] for d in docs)
    if set(panels) != set(start) or set(panels) != set(end):
        raise ValueError("Incompatible panel set")
    for name, panel in panels.items():
        delta = np.asarray(end[name]["translation"]) - start[name]["translation"]
        panel["translation"] = (np.asarray(panel["translation"]) + delta).tolist()
    return out


def world_error(doc, target):
    a, b = (load_garmentcode(d, derive_flip=False) for d in (doc, target))
    if set(a.panels) != set(b.panels):
        return None
    maximum = 0.0
    for name, x in a.panels.items():
        y = b.panels[name]
        if x.endpoints != y.endpoints:
            return None
        for e, f in zip(x.edges, y.edges, strict=True):
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                u = panel_point_3d(x, e.point(t))
                v = panel_point_3d(y, f.point(t))
                if u is None or v is None:
                    return None
                maximum = max(maximum, float(np.linalg.norm(u - v)))
    return maximum


def documents(data, item):
    gid = item["gid"]
    folder = data.joinpath(*gid.split("__"))
    params = folder / (folder.name + "_design_params.yaml")
    if digest(params) != item["design"]:
        raise ValueError("Different enrolled design")
    source = load_yaml(params)["design"]
    original = tuple(leaf["v"] for leaf in leaves(source))
    ranges = tuple(leaf["range"] for leaf in leaves(source))
    current = mixed_receipt(gid, ranges)
    body = folder / (folder.name + "_body_measurements.yaml")
    updated = deepcopy(source)
    length = updated["left"]["sleeve"]["length"]
    length["v"] += 0.12 if length["v"] + 0.12 <= length["range"][1] else -0.12

    def draft(template, qs):
        d = deepcopy(template)
        for leaf, q in zip(leaves(d), qs, strict=True):
            leaf["v"] = q
        return draft_design(gid, body.parent, d, body_file=body)

    def future(qs):
        return tuple(
            min(hi, q + 0.05) if q > 1 else 1.0
            for q, (_, hi) in zip(qs, ranges, strict=True)
        )

    archive = draft(source, original)
    packet = encode(archive, source)
    targets = draft(updated, original), draft(updated, future(original))
    inc = draft(updated, current)
    stripped = deepcopy(updated)
    for leaf in leaves(stripped):
        del leaf["v"]
    inferred, read_q = infer_current(inc, stripped)
    plain = apply(inc, inferred, body, gid, packet, 0.05)
    planned = unpack_sleeves(packet, ranges)
    start = draft(inferred, read_q)
    shifted = tuple(
        move_origins(doc, start, draft(inferred, qs))
        for doc, qs in zip(plain, (planned, future(planned)), strict=True)
    )
    outputs = {
        "archive": (archive, draft(source, future(original))),
        "keep_receipt": (inc, draft(updated, future(current))),
        "declared_current": targets,
        "contour_only": plain,
        "update_origins": shifted,
    }
    return outputs, targets


def evaluate(data, n, item):
    outputs, targets = documents(data, item)
    rows = []
    for method, pair in outputs.items():
        flat = [metric(d, t)["full"] for d, t in zip(pair, targets, strict=True)]
        world = [world_error(d, t) for d, t in zip(pair, targets, strict=True)]
        anchor = [
            translated_anchor_mm(d, t) for d, t in zip(pair, targets, strict=True)
        ]
        rows.append(
            {
                "rank": n,
                "source": item["mask"],
                "method": method,
                "paper_joint": int(all(flat)),
                "joint": int(
                    all(flat) and all(v is not None and v <= 3.0 for v in world)
                ),
                "repair_world_mm": world[0],
                "edit_world_mm": world[1],
                "repair_anchor_mm": anchor[0],
                "edit_anchor_mm": anchor[1],
            }
        )
    return rows


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    plan = a.study / "protocol.json"
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(plan),
            "script": digest(Path(__file__)),
            "receiver": digest(Path(__file__).with_name("apply_sleeve_record.py")),
            "threshold_mm": 3.0,
            "edge_samples": [0.0, 0.25, 0.5, 0.75, 1.0],
        },
    )
    roster = read(plan)["roster"]
    rows = []
    for n, item in enumerate(roster[:1] if a.first else roster, 1):
        path = a.out / f"r{n:03}.csv"
        if not path.exists():
            atomic_table(path, evaluate(a.data, n, item))
        rows.extend(table(path))
    if not a.first:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "study", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
