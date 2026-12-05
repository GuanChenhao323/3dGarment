"""Verify an adaptive longitudinal cap measurement with a repair-contour error budget."""

import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np
from audit_frozen_native_side_intents import SIDES
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from restore_marked_sleeve_curves import cap_refs
from summarize_mixed_export_edits import read as table
from test_blind_mixed_cap_repair import records
from test_blind_sleeve_displacements import receive
from test_equal_length_cap_station import longitudinal, move
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_record import unpack_sleeves

HALF_BUDGET = 1.49


def controls(doc, side):
    pat = load_garmentcode(doc)
    return np.asarray(pat.edge(cap_refs(pat)[f"{side}_sleeve_f"]).pts)


def upper(a, b):
    """Convex hull bound for the parametric difference on eight exact cubic subintervals."""
    d = a - b
    t = np.linspace(0, 1, 9)[:, None]
    u = 1 - t
    v = u**3 * d[0] + 3 * u**2 * t * d[1] + 3 * u * t**2 * d[2] + t**3 * d[3]
    grad = 3 * (u**2 * (d[1] - d[0]) + 2 * u * t * (d[2] - d[1]) + t**2 * (d[3] - d[2]))
    hull = np.vstack((v, v[:-1] + grad[:-1] / 24, v[1:] - grad[1:] / 24))
    return float(np.linalg.norm(hull, axis=1).max())


def certify(src, side, m, original):
    rep = move(src, side, m)
    return rep is not None and upper(original, controls(rep, side)) <= HALF_BUDGET


def pack(mode, src, anchor, prefix):
    cells = []
    payload = bytearray()
    for side in SIDES:
        mid = longitudinal(src, side)
        ref = longitudinal(anchor, side)
        original = controls(src, side)
        code = max(-7, min(7, round((mid - ref) * 64)))
        if mode == "four" or (
            mode == "adaptive" and certify(src, side, ref + code / 64, original)
        ):
            cells.append(code + 7)
            continue
        cells.append(15)
        fine = max(0, min(254, round(mid * 254)))
        if mode == "fine" or certify(src, side, fine / 254, original):
            payload.append(fine)
        else:
            payload.append(255)
            payload.extend(struct.pack(">d", mid))
    if mode == "fine":
        return prefix + payload
    return prefix + bytes([16 * cells[0] + cells[1]]) + payload


def centers(mode, wire, anchor):
    if mode == "fine":
        if len(wire) != 5 or 255 in wire[3:]:
            raise ValueError("Invalid fixed midpoint record")
        return tuple(v / 254 for v in wire[3:])
    i = 4
    out = []
    for side, c in zip(SIDES, divmod(wire[3], 16), strict=True):
        if c < 15:
            out.append(longitudinal(anchor, side) + (c - 7) / 64)
        else:
            v = wire[i]
            i += 1
            if v == 255:
                out.append(struct.unpack(">d", wire[i : i + 8])[0])
                i += 8
            else:
                out.append(v / 254)
    if i != len(wire) or not np.isfinite(out).all():
        raise ValueError("Invalid midpoint payload")
    return tuple(out)


def correct(initial, mids):
    fixed = initial
    representatives = []
    kept = []
    for side, mid in zip(SIDES, mids, strict=True):
        rep = move(fixed, side, mid)
        if rep is None:
            return None, [], []
        rep_ctrl = controls(rep, side)
        close = upper(controls(fixed, side), rep_ctrl) <= HALF_BUDGET
        representatives.append(rep_ctrl)
        kept.append(close)
        if not close:
            fixed = rep
    return fixed, representatives, kept


def assess(a, rank, item, old):
    act = prepare_actions(a.data, item)
    base = act.source
    actual, after = act.draft(act.declared), act.draft(act.future(act.declared))
    rows = []
    for side in SIDES:
        seed = hashlib.sha256((item["gid"] + side + "/cap-station").encode()).digest()
        direction = 1 if seed[0] & 1 else -1
        shifts = [
            direction * (0.055 + 0.075 * int.from_bytes(seed[i : i + 2], "big") / 65535)
            for i in (1, 3)
        ]
        mid = longitudinal(base, side)
        inputs = [
            base,
            move(base, side, mid + shifts[0]),
            move(base, side, mid - shifts[1]),
        ]
        for h, src in enumerate(inputs[:2]):
            for mode in ("four", "fine", "adaptive"):
                if src is not None:
                    prefix = records(src, act.bounds, act.declared)["shape_offset"]
                    q = unpack_sleeves(prefix[:2], act.bounds)
                    anchor = act.draft(q)
                    wire = pack(mode, src, anchor, prefix)
                    mids = centers(mode, wire, anchor)
                    reps = [move(src, s, m) for s, m in zip(SIDES, mids, strict=True)]
                    source_controls = [controls(src, s) for s in SIDES]
                    ref_controls = [
                        controls(x, s) if x is not None else None
                        for x, s in zip(reps, SIDES, strict=True)
                    ]
                    target = relative(src, actual, after)
                for r, cut in enumerate(inputs):
                    row = {
                        "rank": rank,
                        "side": side,
                        "source": h,
                        "receipt": r,
                        "mode": mode,
                        "status": "unsupported_generation",
                        "bytes": None,
                        "source_max_mm": None,
                        "representative_gap_mm": None,
                        "repair_bound_mm": None,
                        "measured_parametric_upper_mm": None,
                        "intact_preserved": None,
                        "intact_sides": None,
                        "joint": 0,
                        "repair_mm": None,
                        "edit_mm": None,
                    }
                    if src is not None and cut is not None:
                        initial, _, _, _ = receive(
                            wire[:3], cut, act.bounds, act.draft, "measured_ratio"
                        )
                        fixed, cur, kept = (
                            correct(initial, mids)
                            if initial is not None
                            else (None, [], [])
                        )
                        row.update(status="unavailable", bytes=len(wire))
                        if fixed is not None and all(
                            x is not None for x in ref_controls
                        ):
                            gap = [
                                upper(c, t)
                                for c, t in zip(cur, ref_controls, strict=True)
                            ]
                            serr = [
                                upper(x, t)
                                for x, t in zip(
                                    source_controls, ref_controls, strict=True
                                )
                            ]
                            bound = max(
                                err + g + (HALF_BUDGET if k else 0.0)
                                for err, g, k in zip(serr, gap, kept, strict=True)
                            )
                            # The two bounds use different subdivisions; direct parametric upper may be looser.
                            measured = max(
                                upper(x, controls(fixed, s))
                                for x, s in zip(source_controls, SIDES, strict=True)
                            )
                            if measured > bound + 1e-7:
                                raise ValueError("Triangle-inequality bound violated")
                            if mode == "adaptive" and max(serr) > HALF_BUDGET + 1e-9:
                                raise ValueError("Uncertified adaptive packet")
                            ep = metric(
                                relative(fixed, anchor, act.draft(act.future(q))),
                                target,
                            )
                            rp = metric(fixed, src)
                            intact = [
                                side_bytes(src, s) == side_bytes(cut, s) for s in SIDES
                            ]
                            row.update(
                                status="scored",
                                source_max_mm=max(serr),
                                representative_gap_mm=max(gap),
                                repair_bound_mm=bound,
                                measured_parametric_upper_mm=measured,
                                intact_sides=sum(intact),
                                intact_preserved=sum(
                                    ok and side_bytes(src, s) == side_bytes(fixed, s)
                                    for ok, s in zip(intact, SIDES, strict=True)
                                ),
                                joint=int(rp["full"] and ep["full"]),
                                repair_mm=rp["sleeve_mm"],
                                edit_mm=ep["sleeve_mm"],
                            )
                    if (
                        old[rank, side, h, r]["status"] == "unsupported_generation"
                    ) != (row["status"] == "unsupported_generation"):
                        raise ValueError(
                            "Different admissible receipts from frozen continuous trial"
                        )
                    rows.append(row)
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    prev = a.previous / "scores.csv"
    if read(a.previous / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Wrong station trial")
    old = {
        (int(r["rank"]), r["side"], int(r["source"]), int(r["receipt"])): r
        for r in table(prev)
        if r["method"] == "shape_offset"
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "previous": digest(prev),
            "code": digest(Path(__file__)),
            "sender_budget_mm": HALF_BUDGET,
            "receiver_budget_mm": HALF_BUDGET,
            "coordinate": "longitudinal parametric cubic midpoint",
            "coarse_grid": "1/64 chord relative to decoded template, -7..7",
            "escape": "absolute 0..254/254 or byte 255 followed by binary64",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, assess(a, rank, item, old))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
