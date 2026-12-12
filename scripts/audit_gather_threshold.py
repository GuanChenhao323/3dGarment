"""Training-only disagreement between declared gathers and a measured ratio threshold."""

import argparse
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE, OPEN
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import write


def labels(tokens, a, b):
    if a.shape != b.shape or a.shape != (len(tokens), 2):
        raise ValueError("Unpaired targets")
    mask = (tokens >= OPEN) & (tokens < CLOSE)
    for y in (a, b):
        k = y[:, 0]
        if (
            not np.isfinite(y).all()
            or np.any(y[~mask])
            or np.any(k != np.rint(k))
            or np.any((k < 0) | (k > 4))
            or np.any(y[:, 1] < 0)
            or np.any(y[k == 0, 1])
        ):
            raise ValueError("Bad operation")
    return a[mask], b[mask]


def optimum(a, b):
    # An ordinary seam costs one when switched to gather. A reference
    # gather saves one only if its direction is recoverable.
    idx = b[:, 0] != 0
    delta = np.where(a[:, 0] < 3, 1, np.where((a[:, 0] - b[:, 0]) % 2 == 0, -1, 0))
    values, inv = np.unique(b[idx, 1], return_inverse=True)
    changes = np.bincount(inv, weights=delta[idx])
    costs = int((a[:, 0] >= 3).sum()) + np.r_[0, changes[::-1].cumsum()]
    j = int(costs.argmin())
    cutoff = float(values[-j]) if j else None
    return cutoff, int(costs[j])


def summarize(a, b):
    cutoff, minimum = optimum(a, b)
    modal = (a[:, 0] >= 3) & (abs(a[:, 1] - np.log(1.10)) < 1e-7)
    groups = {
        "seam_equal": a[:, 0] == 0,
        "ease": np.isin(a[:, 0], [1, 2]),
        "mode": modal,
        "other": (a[:, 0] >= 3) & ~modal,
        "total": np.ones(len(a), bool),
    }
    src = a[:, 0] >= 3
    wrong = (a[:, 0] - b[:, 0]) % 2 != 0
    rows = []
    for name, g in (
        ("measured", b[:, 0] >= 3),
        (
            "oracle",
            (b[:, 0] != 0) & (b[:, 1] >= (cutoff if cutoff is not None else np.inf)),
        ),
    ):
        for k, m in groups.items():
            v = {
                "n": int(m.sum()),
                "proposed": int((m & g).sum()),
                "correct": int((m & g & src & ~wrong).sum()),
                "reverse": int((m & g & src & wrong).sum()),
                "missed": int((m & ~g & src).sum()),
                "false_gather": int((m & g & ~src).sum()),
                "zero": int((m & (b[:, 0] == 0)).sum()),
                "clipped": int((m & g & (b[:, 1] > np.log(3) + 1e-6)).sum()),
            }
            cost = v["missed"] + v["reverse"] + v["false_gather"]
            rows.append(dict(method=name, kind=k, errors=cost, **v))
    if rows[-1]["errors"] != minimum or minimum > rows[4]["errors"]:
        raise ValueError("Wrong threshold scan")
    return rows, cutoff


def run(data, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg = read(data / "protocol.json")
    if any(
        cfg["files"][k] != digest(data / k)
        for k in ("geometry.npy", "program.npy", "shapes.npz")
    ):
        raise ValueError("Unsealed labels")
    n = 128 if small else 10000
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens, offsets = z["steps"][:, 0], z["offsets"]
    if (
        len(offsets) != 10001
        or offsets[-1] != len(tokens)
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ValueError("Wrong cohort")
    arrays = [
        np.load(data / (k + ".npy"), allow_pickle=False)
        for k in ("program", "geometry")
    ]
    stop = offsets[n]
    rows, cutoff = summarize(*labels(tokens[:stop], *(a[:stop] for a in arrays)))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "n": n,
            "source": digest(data / "protocol.json"),
            "code": digest(Path(__file__)),
            "cutoff_log": cutoff,
            "rows": rows,
        },
    )
    write(out / "summary.csv", rows)
    print(
        n,
        rows[4]["n"],
        rows[4]["errors"],
        rows[-1]["errors"],
        float(np.exp(cutoff)) if cutoff is not None else None,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    run(**vars(parser.parse_args()))
