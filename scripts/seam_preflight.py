"""Store one pass/fail bit per ordered stitch pair before a pattern is damaged."""

import numpy as np
from compare_visible_repairs import pair
from repair_rectangular_panels import residual
from test_frozen_seam_memory import parsed


def pack_flags(pattern, keys, prediction=None):
    labels = parsed(prediction) if prediction is not None else None
    flags = []
    for k in keys:
        if labels is None:
            op = ["seam_equal", *k]
        elif len(labels.get(k, ())) == 1:
            op = labels[k][0]
        else:
            flags.append(False)
            continue
        flags.append(residual(pattern, op) <= 3)
    return np.packbits(flags, bitorder="little").tobytes()


def retain(received, keys, ops, packet):
    if len(packet) != (len(keys) + 7) // 8:
        raise ValueError("Wrong number of stitch flags")
    bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8), bitorder="little")
    allow = dict(zip(keys, bits[: len(keys)], strict=True))
    return [op for op in ops if allow[pair(*op[1:3])] or residual(received, op) <= 3]


def edge_points(pattern, op):
    return np.array(
        [
            pattern.edge(tuple(e)).point(t)
            for e in op[1:3]
            for t in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
    )


def compare_flags(clean, raw, keys, ops, clean_prediction):
    clean_keys = sorted({pair(st.a, st.b) for st in clean.stitches})
    if clean_keys != keys:
        raise ValueError("Source addresses changed")
    prior = pack_flags(clean, clean_keys, clean_prediction)
    ruler = pack_flags(clean, clean_keys)
    # Diagnostic upper-information control has both complete patterns at decision time.
    touched = [
        op
        for op in ops
        if residual(raw, op) <= 3
        or np.max(np.abs(edge_points(clean, op) - edge_points(raw, op))) > 1e-6
    ]
    return {
        "input": [],
        "predicted": ops,
        "clean_model": retain(raw, keys, ops, prior),
        "clean_ruler": retain(raw, keys, ops, ruler),
        "changed_oracle": touched,
    }
