"""Test source seam lengths and signed curve marks on two-sided sleeve repair and editing."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import duckdb
import numpy as np
from archived_sleeve_ratio import joins
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from sleeve_curve_witness import SCALARS, CapFrame, encode, restore
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode

CONDITIONS = ("intact", "right_one", "both_one", "both_two")
SIDES = ("right", "left")


def front_caps(pat, arm):
    roles = joins(pat)[1]
    ms = measurements(pat, arm)
    out = {}
    for side in SIDES:
        ref = roles[side, "f"][0]
        edge = pat.edge(ref)
        if edge.kind != "cubic" or ms is None:
            return None
        hem = ms[ref[0]][3]
        wrist = pat.panels[ref[0]].vertices[list(hem)].mean(axis=0)
        out[side] = (ref, CapFrame.from_edge(edge, wrist))
    return out


def set_caps(doc, pat, roles, controls):
    changed = deepcopy(pat)
    for side, (ref, frame) in roles.items():
        frame.apply(changed.edge(ref), controls[side])
    encoded, _ = native_edges(doc, changed)
    # Keep every other piece of native data and its original indexing.
    result = deepcopy(doc)
    for panel, i in (v[0] for v in roles.values()):
        if pat.panels[panel].meta.get("reversed", False):
            i = len(pat.panels[panel].edges) - i - 1
        result["pattern"]["panels"][panel]["edges"][i]["curvature"] = encoded[
            "pattern"
        ]["panels"][panel]["edges"][i]["curvature"]
    return result


def damage(controls, roles, condition):
    out = {s: c.copy() for s, c in controls.items()}
    for side, c in out.items():
        if condition == "intact" or (condition == "right_one" and side == "left"):
            continue
        chord = roles[side][1].chord
        c[1, 1] += 0.15 * chord
        if condition == "both_two":
            c[0, 1] -= 0.075 * chord
    return out


def recover(incoming, arm, method, packets):
    current = load_garmentcode(incoming)
    roles = front_caps(current, arm)
    coords = {s: f.coordinates(current.edge(ref)) for s, (ref, f) in roles.items()}
    if method == "keep":
        return incoming
    if method == "left_copy":
        coords["right"] = (
            coords["left"] * roles["right"][1].chord / roles["left"][1].chord
        )
    else:
        for side, c in coords.items():
            coords[side] = restore(method, c, roles[side][1].chord, packets[side])
    return set_caps(incoming, current, roles, coords)


def case(history, rank, source, goal, arm):
    src = load_garmentcode(source)
    end = load_garmentcode(goal)
    ms = measurements(end, arm)
    reach = ms["right_sleeve_f"][0] if ms else None
    roles = front_caps(src, arm)
    if roles is None:
        for condition in CONDITIONS:
            for m in SCALARS:
                yield {
                    "history": history,
                    "rank": rank,
                    "condition": condition,
                    "method": m,
                    "status": "unsupported_source",
                    "repair": 0,
                    "edit": 0,
                    "joint": 0,
                }
        return
    ctrl = {s: f.coordinates(src.edge(ref)) for s, (ref, f) in roles.items()}
    messages = {
        m: {s: encode(m, c, roles[s][1].chord) for s, c in ctrl.items()}
        for m in SCALARS
    }
    for condition in CONDITIONS:
        receipt = (
            source
            if condition == "intact"
            else set_caps(source, src, roles, damage(ctrl, roles, condition))
        )
        for m in SCALARS:
            fixed = recover(receipt, arm, m, messages[m])
            pat = load_garmentcode(fixed)
            shaped = lengthen(fixed, arm, reach, "fraction", fixed_wrist=True)
            repaired = score(fixed, src)
            edited = score(shaped, end)
            edges = [(src.edge(ref), pat.edge(ref)) for ref, _ in roles.values()]
            lens = max(abs(e.length() - f.length()) for e, f in edges)
            bounds = [edge_bounds(e, f, 0.025, 0) for e, f in edges]
            serial_change = max(
                np.max(np.abs(np.asarray(e.pts) - np.asarray(f.pts))) for e, f in edges
            )
            yield {
                "history": history,
                "rank": rank,
                "condition": condition,
                "method": m,
                "status": "scored",
                "bits_per_edge": 16 * SCALARS[m],
                "original_unchanged": int(serial_change < 1e-8),
                "max_seam_mm": lens,
                "contour_low_mm": max(x[0] for x in bounds),
                "contour_high_mm": max(x[1] for x in bounds),
                "repair": repaired["full"],
                "edit": edited["full"],
                "joint": repaired["full"] * edited["full"],
                "target_status": edited["status"],
            }


def run(a):
    reg = a.roster / "registration.json"
    meta = read(reg)
    manifest = a.source / "input_manifest.json"
    inputs = read(manifest)
    if (
        inputs["registry"] != digest(reg)
        or len(meta["cases"]) != 12
        or len(meta["published_plain"]) != 12
    ):
        raise ValueError("Wrong registered external inputs")
    roster = {}
    for h, cases in (("plain", meta["published_plain"]), ("gather", meta["cases"])):
        for n, c in enumerate(cases[: a.per_class], 1):
            roster[c["gid"].split("__")[-1]] = (h, n, c)
    if len(roster) != 2 * a.per_class:
        raise ValueError("Duplicate registered design")
    by_key = {
        (r["history"], r["rank"]): r for r in inputs["rows"] if r["mode"] == "intact"
    }
    a.out.mkdir(exist_ok=True, parents=True)
    protocol = {
        "registration": digest(reg),
        "manifest": digest(manifest),
        "script": digest(Path(__file__)),
        "codec": digest(Path(__file__).with_name("sleeve_curve_witness.py")),
        "conditions": list(CONDITIONS),
        "methods": SCALARS,
    }
    record_json(a.out / "protocol.json", protocol)
    sig = digest(a.out / "protocol.json")
    con = duckdb.connect(config={"threads": 1})
    selected = con.execute(
        "select idx,edited_pattern from read_parquet(?) where idx in (select unnest(?))",
        [str(a.snapshot / "gcd-mm.parquet"), list(roster)],
    ).fetchall()
    if len(selected) != len(roster) or {idx for idx, _ in selected} != set(roster):
        raise ValueError("Published target mismatch")
    rows = []
    for idx, raw in selected:
        h, n, c = roster[idx]
        stamp = a.out / f"{h}{n}.json"
        if not stamp.exists():
            item = by_key[h, n]
            file = a.source / item["relative"]
            if digest(file) != item["source_sha256"]:
                raise ValueError("Changed published source")
            src = read(file)
            end = {"pattern": json.loads(raw), "properties": src["properties"]}
            folder = a.dataset.joinpath(*c["gid"].split("__"))
            arm = (
                10
                * load_yaml(folder / (idx + "_body_measurements.yaml"))["body"][
                    "arm_length"
                ]
            )
            result = list(case(h, n, src, end, arm))
            record_json(stamp, {"protocol": sig, "rows": result})
        found = read(stamp)
        if found["protocol"] != sig or len(found["rows"]) != len(CONDITIONS) * len(
            SCALARS
        ):
            raise ValueError("Incomplete curve study")
        rows.extend(found["rows"])
    save(a.out / f"scores{len(roster)}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "snapshot", "roster", "source", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--per-class", type=int, choices=(1, 12), default=12)
    run(p.parse_args())
