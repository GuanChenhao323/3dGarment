"""Test cap-shape records on crossed changes to longitudinal and normal cubic handles."""

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
from audit_frozen_native_side_intents import SIDES
from certify_sleeve_cap_station import centers, controls, correct, pack, upper
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from scipy.optimize import brentq
from summarize_mixed_export_edits import read as table
from test_blind_mixed_cap_repair import records
from test_blind_sleeve_displacements import receive
from test_equal_length_cap_histories import front
from test_equal_length_cap_station import describe, longitudinal, move, unit_length
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core.cap_handoff import pack_cap_controls, restore_cap_controls
from sewable.core.sleeve_record import unpack_sleeves


def change_balance(base, side):
    c = np.array(front(base, side)["params"], dtype=float)
    initial = unit_length(c)
    normals = c[:, 1]
    mean = float(normals.mean())
    # Reduce the normal-handle difference to one quarter without changing its sign.
    normals[:] = mean + 0.25 * (normals - mean)

    def err(k):
        return unit_length(c * [1, k]) - initial

    if err(0) >= 0 or err(64) <= 0:
        return None
    normals *= brentq(err, 0, 64, xtol=1e-13)
    new = deepcopy(base)
    front(new, side)["params"] = c.tolist()
    return new


def handles(doc):
    return np.asarray([front(doc, s)["params"] for s in SIDES])


def apply_handles(doc, codes, keep):
    fixed = deepcopy(doc)
    for s, c, k in zip(SIDES, codes, keep, strict=True):
        if not k:
            front(fixed, s)["params"] = c.tolist()
    return fixed


def assess(a, rank, item):
    act = prepare_actions(a.data, item)
    base = act.source
    actual, after = act.draft(act.declared), act.draft(act.future(act.declared))
    rows = []
    for side in SIDES:
        seed = hashlib.sha256((item["gid"] + side + "/cap-station").encode()).digest()
        dx = (1 if seed[0] & 1 else -1) * (
            0.055 + 0.075 * int.from_bytes(seed[1:3], "big") / 65535
        )
        mid = longitudinal(base, side)
        normal = change_balance(base, side)
        docs = {
            "published": base,
            "longitudinal": move(base, side, mid + dx),
            "normal": normal,
            "both": move(normal, side, mid + dx) if normal is not None else None,
        }
        details = {
            k: describe(v, side) if v is not None else None for k, v in docs.items()
        }
        for h, src in docs.items():
            if src is not None:
                target = relative(src, actual, after)
                prefix = records(src, act.bounds, act.declared)["shape_offset"]
                q = unpack_sleeves(prefix[:2], act.bounds)
                anchor, edit_anchor = act.draft(q), act.draft(act.future(q))
                anchor_handles = handles(anchor)
                source_controls = [controls(src, s) for s in SIDES]
                chords = [float(np.linalg.norm(c[-1] - c[0])) for c in source_controls]
                middle = pack("adaptive", src, anchor, prefix)
                sparse = pack_cap_controls(handles(src), anchor_handles, chords)
                complete = pack_cap_controls(
                    handles(src), anchor_handles, chords, subset=False
                )
                packets = {
                    "shape_offset": prefix,
                    "template": prefix,
                    "station": middle,
                    "sparse_controls": prefix + sparse,
                    "rounded_controls": prefix + complete,
                }
            for r, cut in docs.items():
                supported = src is not None and cut is not None
                if supported:
                    initial, baseline, _, _ = receive(
                        prefix, cut, act.bounds, act.draft, "measured_ratio"
                    )
                    intact = [side_bytes(src, s) == side_bytes(cut, s) for s in SIDES]
                    if initial is not None:
                        recv = [controls(initial, s) for s in SIDES]
                        error = max(
                            np.linalg.norm(cc[[0, -1]] - sc[[0, -1]], axis=1).max()
                            for cc, sc in zip(recv, source_controls, strict=True)
                        )
                        lengths = [float(np.linalg.norm(c[-1] - c[0])) for c in recv]
                for m in (
                    "shape_offset",
                    "template",
                    "station",
                    "sparse_controls",
                    "rounded_controls",
                ):
                    row = {
                        "rank": rank,
                        "side": side,
                        "source": h,
                        "receipt": r,
                        "method": m,
                        "status": "unsupported_generation",
                        "bytes": None,
                        "source_cross": None,
                        "receipt_cross": None,
                        "length_gap_mm": None,
                        "frame_gap_mm": None,
                        "intact_sides": None,
                        "intact_preserved": None,
                        "cap_upper_mm": None,
                        "joint": 0,
                        "repair_mm": None,
                        "edit_mm": None,
                    }
                    if supported:
                        wire = packets[m]
                        row.update(
                            status="unavailable",
                            bytes=len(wire),
                            source_cross=details[h][1],
                            receipt_cross=details[r][1],
                            length_gap_mm=abs(details[h][2] - details[r][2]),
                            intact_sides=sum(intact),
                        )
                        if initial is not None:
                            row["frame_gap_mm"] = error
                            if m == "shape_offset":
                                fixed = initial
                            elif m == "station":
                                fixed, _, _ = correct(
                                    initial, centers("adaptive", wire, anchor)
                                )
                            else:
                                extra = b"\0" if m == "template" else wire[3:]
                                decoded, keep = restore_cap_controls(
                                    extra, handles(initial), anchor_handles, lengths
                                )
                                fixed = apply_handles(initial, decoded, keep)
                            if fixed is not None:
                                edited = (
                                    baseline
                                    if m == "shape_offset"
                                    else relative(fixed, anchor, edit_anchor)
                                )
                                rp, ep = metric(fixed, src), metric(edited, target)
                                u = max(
                                    upper(sc, controls(fixed, s))
                                    for s, sc in zip(
                                        SIDES, source_controls, strict=True
                                    )
                                )
                                if (
                                    m in ("sparse_controls", "rounded_controls")
                                    and error < 1e-9
                                    and u > 2.98 + 1e-7
                                ):
                                    raise ValueError(
                                        "Common-frame certified cap missed its bound"
                                    )
                                row.update(
                                    status="scored",
                                    cap_upper_mm=u,
                                    joint=int(rp["full"] and ep["full"]),
                                    intact_preserved=sum(
                                        k and side_bytes(src, s) == side_bytes(fixed, s)
                                        for k, s in zip(intact, SIDES, strict=True)
                                    ),
                                    repair_mm=rp["sleeve_mm"],
                                    edit_mm=ep["sleeve_mm"],
                                )
                    rows.append(row)
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if cohort["positions"] not in ([1729, 1878], [1345, 1728]):
        raise ValueError("Wrong crossed trial cohort")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "codec": digest(
                Path(__file__).resolve().parents[1] / "sewable/core/cap_handoff.py"
            ),
            "sources_and_receipts": ["published", "longitudinal", "normal", "both"],
            "geometry": "normal differences multiplied by 0.25 then same arc length recovered by positive scale",
            "shared_frame": "same native front cap endpoints and order on each side",
        },
    )
    rows = []
    for rank, item in enumerate(cohort["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, assess(a, rank, item))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
