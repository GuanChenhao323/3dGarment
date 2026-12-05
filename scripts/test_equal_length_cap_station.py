"""Test same-orientation, equal-length sleeve shape changes using a quantized midpoint measurement."""

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
from audit_frozen_native_side_intents import SIDES
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from restore_marked_sleeve_curves import cap_refs
from scipy.integrate import quad
from scipy.optimize import brentq
from summarize_mixed_export_edits import read as table
from test_blind_mixed_cap_repair import records
from test_blind_sleeve_displacements import receive
from test_equal_length_cap_histories import front, sign
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.compile.geom import self_intersections
from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_record import unpack_sleeves


def longitudinal(doc, side):
    (x, _), (u, _) = front(doc, side)["params"]
    return 0.125 + 0.375 * (x + u)


def unit_length(controls):
    a, b, c = 3 * np.diff(np.vstack(([0, 0], controls, [1, 0])), axis=0)

    def speed(t):
        return np.linalg.norm((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t**2 * c)

    return quad(speed, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]


def move(doc, side, m):
    controls = np.array(front(doc, side)["params"], dtype=float)
    dx = (m - longitudinal(doc, side)) / 0.75
    if abs(dx) < 1e-13:
        return doc
    target = unit_length(controls)
    controls[:, 0] += dx

    def err(scale):
        return unit_length(controls * [1, scale]) - target

    if err(0) >= 0 or err(16) <= 0:
        return None
    controls[:, 1] *= brentq(err, 0, 16, xtol=1e-13)
    result = deepcopy(doc)
    front(result, side)["params"] = controls.tolist()
    return result


def code(mode, m, ref):
    if mode == "absolute":
        return min(15, max(0, round(m * 15)))
    if mode == "residual":
        tick = round((m - ref) * 64)
        return tick + 7 if -7 <= tick <= 7 else 15
    return round(m * 64) % 16


def restore(mode, packet, cut, anchor, exact=None):
    for side, nibble in zip(SIDES, divmod(packet[-1], 16), strict=True):
        m, ref = longitudinal(cut, side), longitudinal(anchor, side)
        if mode == "oracle":
            new = exact[side]
        elif mode == "template":
            if round((m - ref) * 64) == 0:
                continue
            new = ref
        elif mode == "residual" and nibble == 15:
            return None
        elif mode == "absolute":
            if code(mode, m, ref) == nibble:
                continue
            new = nibble / 15
        elif mode == "residual":
            if code(mode, m, ref) == nibble:
                continue
            new = ref + (nibble - 7) / 64
        else:
            origin = m if mode == "mod_received" else ref
            new = (nibble + 16 * round((origin * 64 - nibble) / 16)) / 64
            if round(m * 64) == round(new * 64):
                continue
        cut = move(cut, side, new)
        if cut is None:
            return None
    return cut


def describe(doc, side):
    if doc is None:
        return None
    panel = f"{side}_sleeve_f"
    pat = load_garmentcode(doc)
    edge = pat.edge(cap_refs(pat)[panel])
    length = unit_length(front(doc, side)["params"]) * edge.chord()
    return edge, len(self_intersections(pat.panels[panel].outline(0.025))), length


def assess(a, rank, item):
    act = prepare_actions(a.data, item)
    base = act.source
    actual = act.draft(act.declared)
    future = act.draft(act.future(act.declared))
    methods = {
        "shape_offset": 3,
        "template": 3,
        "absolute": 4,
        "residual": 4,
        "mod_received": 4,
        "mod_template": 4,
        "oracle": None,
    }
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
        shapes = [describe(doc, side) for doc in inputs]
        packets = [
            records(doc, act.bounds, act.declared)["shape_offset"]
            if doc is not None
            else None
            for doc in inputs
        ]
        q = unpack_sleeves(packets[0][:2], act.bounds)
        anchor, next_anchor = act.draft(q), act.draft(act.future(q))
        ref = {s: longitudinal(anchor, s) for s in SIDES}
        for h, src in enumerate(inputs[:2]):
            target = relative(src, actual, future) if src is not None else None
            exact = (
                {s: longitudinal(src, s) for s in SIDES} if src is not None else None
            )
            for r, cut in enumerate(inputs):
                shared = {
                    "rank": rank,
                    "side": side,
                    "source": h,
                    "receipt": r,
                    "challenged": int(h != r),
                    "same_packet": None,
                    "source_cross": None,
                    "receipt_cross": None,
                    "min_shape_gap_mm": None,
                    "receipt_length_gap_mm": None,
                    "same_sign": None,
                }
                supported = src is not None and cut is not None
                if supported:
                    shared.update(
                        same_packet=int(packets[h] == packets[r]),
                        source_cross=shapes[h][1],
                        receipt_cross=shapes[r][1],
                        min_shape_gap_mm=edge_bounds(
                            shapes[h][0], shapes[r][0], 0.025, 0
                        )[0],
                        receipt_length_gap_mm=abs(shapes[r][2] - shapes[0][2]),
                        same_sign=int(sign(src, side) == sign(cut, side)),
                    )
                    initial, initial_edit, _, _ = receive(
                        packets[h], cut, act.bounds, act.draft, "measured_ratio"
                    )
                for mode, cost in methods.items():
                    row = {
                        **shared,
                        "method": mode,
                        "bytes": cost,
                        "status": "unsupported_generation",
                        "joint": 0,
                        "repair_mm": None,
                        "edit_mm": None,
                    }
                    if supported:
                        fixed, edited = initial, initial_edit
                        if mode != "shape_offset" and initial is not None:
                            if mode in ("oracle", "template"):
                                wire = packets[h]
                            else:
                                ticks = [code(mode, exact[s], ref[s]) for s in SIDES]
                                wire = packets[h] + bytes([16 * ticks[0] + ticks[1]])
                            fixed = restore(
                                mode,
                                wire,
                                initial,
                                anchor,
                                exact if mode == "oracle" else None,
                            )
                            edited = (
                                relative(fixed, anchor, next_anchor)
                                if fixed is not None
                                else None
                            )
                        rp, ep = metric(fixed, src), metric(edited, target)
                        row.update(
                            status="scored" if fixed is not None else "unavailable",
                            joint=int(rp["full"] and ep["full"]),
                            repair_mm=rp["sleeve_mm"],
                            edit_mm=ep["sleeve_mm"],
                        )
                    rows.append(row)
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if cohort["positions"] not in ([1729, 1878], [1345, 1728]):
        raise ValueError("Wrong garment cohort")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "cases": "each bilateral design, side, source and receipt; unsupported included",
            "step": "1/64 chord in dimensionless cubic midpoint projection",
            "length": "adaptive quadrature",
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
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
