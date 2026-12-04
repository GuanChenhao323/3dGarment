"""Recover the original gather after a legitimate left-sleeve length edit and incidental fullness damage."""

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
from test_sleeve_records_without_current_settings import mixed_receipt
from sewable.core.pattern import load_garmentcode


def translated_anchor_mm(doc, target):
    if doc is None:
        return None
    a, b = load_garmentcode(doc).panels, load_garmentcode(target).panels
    if set(a) != set(b):
        return None
    diffs = []
    for name in a:
        x, y = (
            p.placement.get("translation") if p.placement is not None else None
            for p in (a[name], b[name])
        )
        if x is None or y is None:
            return None
        diffs.append(np.linalg.norm(np.asarray(x) - y))
    return float(max(diffs))


def evaluate(a, n, item):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    sid = folder.name
    cf = folder / (sid + "_design_params.yaml")
    if digest(cf) != item["design"]:
        raise ValueError("Different registered source")
    original = load_yaml(cf)["design"]
    qs = tuple(v["v"] for v in leaves(original))
    ranges = [v["range"] for v in leaves(original)]
    damaged = mixed_receipt(gid, ranges)
    changed = deepcopy(original)
    length = changed["left"]["sleeve"]["length"]
    before = length["v"]
    after = before + 0.12 if before + 0.12 <= length["range"][1] else before - 0.12
    if not length["range"][0] <= after <= length["range"][1]:
        raise ValueError("Unsupported sleeve length range")
    length["v"] = after

    def future(qs):
        return tuple(
            min(hi, v + 0.05) if v > 1 else 1.0
            for v, (_, hi) in zip(qs, ranges, strict=True)
        )

    def native(template, values):
        d = deepcopy(template)
        for v, q in zip(leaves(d), values, strict=True):
            v["v"] = q
        return draft_design(gid, folder, d)

    src = native(original, qs)
    packet = encode(src, original)
    target = native(changed, qs)
    next_target = native(changed, future(qs))
    inc = native(changed, damaged)
    outputs = {
        "archive": (src, native(original, future(qs))),
        "keep_receipt": (inc, native(changed, future(damaged))),
        "declared_current": (native(changed, qs), native(changed, future(qs))),
    }
    for name, template in (
        ("record_current_length", changed),
        ("record_stale_length", original),
    ):
        rest = deepcopy(template)
        for v in leaves(rest):
            del v["v"]
        inferred, _ = infer_current(inc, rest)
        try:
            outputs[name] = apply(
                inc,
                inferred,
                folder / (sid + "_body_measurements.yaml"),
                gid,
                packet,
                0.05,
            )
        except ValueError as e:
            if str(e) != "Native sleeve edit changed incompatible topology":
                raise
            outputs[name] = None, None
    rows = []
    for name, (fixed, edited) in outputs.items():
        r, e = metric(fixed, target), metric(edited, next_target)
        rows.append(
            dict(
                rank=n,
                source=item["mask"],
                left_length_before=before,
                left_length_after=after,
                method=name,
                repair_status=r["status"],
                edit_status=e["status"],
                repair=r["full"],
                edit=e["full"],
                joint=r["full"] * e["full"],
                repair_mm=r["sleeve_mm"],
                edit_mm=e["sleeve_mm"],
                repair_other_mm=r.get("other_mm"),
                edit_other_mm=e.get("other_mm"),
                repair_anchor_mm=translated_anchor_mm(fixed, target),
                edit_anchor_mm=translated_anchor_mm(edited, next_target),
            )
        )
    return rows


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.study / "protocol.json"
    record_json(
        a.out / "protocol.json",
        dict(
            enrollment=digest(p),
            script=digest(Path(__file__)),
            receiver=digest(Path(__file__).with_name("apply_sleeve_record.py")),
        ),
    )
    roster = read(p)["roster"]
    rows = []
    for n, item in enumerate(roster[:1] if a.first else roster, 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            atomic_table(dest, evaluate(a, n, item))
        rows.extend(table(dest))
    if not a.first:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
