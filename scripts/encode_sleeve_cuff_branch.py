"""Compare fixed-budget archives for the two active branches of a native sleeve cuff."""

import math
from statistics import median

from edit_clamped_sleeve_and_cuff import cuff_geometry, edit
from test_external_sleeve_length_handoffs import measurements
from test_paired_release_grading import score

from sewable.core.pattern import load_garmentcode

METHODS = (
    "paper",
    "branch_only",
    "length_only",
    "limit_only",
    "split",
    "branch_record",
    "exact",
)


def encode_uniform(value, bounds, bits):
    lo, hi = bounds
    if not lo - 1e-8 <= value <= hi + 1e-8 or hi <= lo or bits <= 0:
        raise ValueError("Outside parameter archive range")
    return max(
        0,
        min(
            (1 << bits) - 1,
            math.floor((value - lo) / (hi - lo) * ((1 << bits) - 1) + 0.5),
        ),
    )


def decode_uniform(code, bounds, bits):
    if not 0 <= code < (1 << bits):
        raise ValueError("Invalid archive")
    return bounds[0] + (bounds[1] - bounds[0]) * code / ((1 << bits) - 1)


def encode(method, bits, k, limit, has_cuff, k_range, c_range):
    # k and limit are dimensionless author fields, available before damage.
    growing = int(has_cuff and limit > 0.7 * k)
    if method == "paper":
        return None, 0
    if method == "branch_only":
        return growing, 1
    if method == "length_only":
        return encode_uniform(k, k_range, bits), bits
    if method == "limit_only":
        return encode_uniform(limit, c_range, bits), bits
    if method == "split":
        nk = bits // 2
        nc = bits - nk
        return (encode_uniform(k, k_range, nk) << nc) | encode_uniform(
            limit, c_range, nc
        ), bits
    if method == "branch_record":
        scalar = (
            encode_uniform(limit, c_range, bits - 1)
            if growing
            else encode_uniform(k, k_range, bits - 1)
        )
        return (growing << (bits - 1)) | scalar, bits
    raise ValueError("Unknown encoder")


def receive(method, code, bits, band, arm, k_range, c_range):
    if method == "paper":
        return None, None
    k = limit = None
    if method == "length_only":
        k = decode_uniform(code, k_range, bits)
    elif method == "limit_only":
        limit = arm * decode_uniform(code, c_range, bits)
    elif method == "split":
        nk = bits // 2
        nc = bits - nk
        k = decode_uniform(code >> nc, k_range, nk)
        limit = arm * decode_uniform(code % (1 << nc), c_range, nc)
    else:
        tag = code if method == "branch_only" else code >> (bits - 1)
        if tag == 1:
            k = band / (0.7 * arm)
            cap = (
                c_range[1]
                if method == "branch_only"
                else decode_uniform(code % (1 << (bits - 1)), c_range, bits - 1)
            )
            limit = arm * cap
        elif tag == 0:
            limit = band
            if method == "branch_record":
                k = decode_uniform(code % (1 << (bits - 1)), k_range, bits - 1)
        else:
            raise ValueError("Invalid cuff branch")
    # The present cuff must fit both bounds regardless of the chosen code.
    if k is not None:
        k = max(k, band / (0.7 * arm))
    if limit is not None:
        limit = max(limit, band)
    return k, limit


def length_from_cell(method, code, bits, bounds, spans, band, arm, fallback):
    """Resolve a recorded quantization cell using only the received four panels."""
    if method == "length_only":
        index, width = code, bits
    elif method == "split":
        width = bits // 2
        index = code >> (bits - width)
    elif method == "branch_record" and code >> (bits - 1) == 0:
        width = bits - 1
        index = code % (1 << width)
    else:
        return fallback

    step = (bounds[1] - bounds[0]) / ((1 << width) - 1)
    center = decode_uniform(index, bounds, width)
    lo = max(bounds[0], center - step / 2, band / (0.7 * arm))
    hi = min(bounds[1], center + step / 2)
    estimates = []
    for reach, den, _, _ in spans.values():
        if den <= 0:
            raise ValueError("Invalid effective arm length")
        hi = min(hi, (max(50.0, reach) + 3.0 + band) / den)
        if reach > 50.1:
            lo = max(lo, (reach - 3.0 + band) / den)
            estimates.append((reach + band) / den)
    if hi < lo:
        return fallback
    return min(hi, max(lo, median(estimates))) if estimates else (lo + hi) / 2


def grade_archives(
    docs,
    goals,
    prior,
    rp,
    arm,
    k,
    limit,
    has_cuff,
    k_range,
    c_range,
    budgets,
    use_cells=False,
):
    rows = []
    for name in ("source_cut", "interactive3"):
        doc = docs[name]
        pat = load_garmentcode(doc)
        _, band = cuff_geometry(pat)
        spans = measurements(pat, arm) if use_cells else None
        seen = {}
        for budget in budgets:
            if budget < 3 or budget > 16:
                raise ValueError("Expected 3--16 total packet bits")
            for method in METHODS:
                if method == "exact":
                    code = sent = None
                    params = (k, arm * limit)
                else:
                    code, sent = encode(
                        method, budget, k, limit, has_cuff, k_range, c_range
                    )
                    params = receive(method, code, budget, band, arm, k_range, c_range)
                    if use_cells:
                        params = (
                            length_from_cell(
                                method,
                                code,
                                budget,
                                k_range,
                                spans,
                                band,
                                arm,
                                params[0],
                            ),
                            params[1],
                        )
                for delta, target in goals.items():
                    key = (delta, *params)
                    if key not in seen:
                        out, _ = edit(
                            doc,
                            arm,
                            delta,
                            stored_length=params[0],
                            stored_limit=params[1],
                        )
                        seen[key] = score(out, target)
                    g = seen[key]
                    if delta == 0.05 and method in ("paper", "exact"):
                        old = prior[name, "paper" if method == "paper" else "both"]
                        if g["full"] != int(old["edit"]) or (
                            g["sleeve_mm"] is not None
                            and abs(g["sleeve_mm"] - float(old["sleeve_upper_mm"]))
                            > 1e-5
                        ):
                            raise ValueError(
                                "Different exact or geometry-only editing control"
                            )
                    rows.append(
                        {
                            "input": name,
                            "delta": delta,
                            "method": method,
                            "budget": budget,
                            "sent_bits": sent,
                            "symbol": code,
                            "repair": rp[name],
                            "edit": g["full"],
                            "joint": rp[name] * g["full"],
                            "sleeve_upper_mm": g["sleeve_mm"],
                            "other_upper_mm": g["other_mm"],
                        }
                    )
    return rows
