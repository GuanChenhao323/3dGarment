"""Cluster paired topology-probe contrasts by design and audit target residuals."""

import argparse
from pathlib import Path

import numpy as np
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from probe_receiver_context import METHODS, summary
from seam_fragments import signature
from summarize_visual_mates import write

TESTS = [(m, "aligned", m, "shifted") for m in METHODS] + [
    ("shared", "aligned", m, "aligned") for m in METHODS[:-1]
]
FIELDS = ("correct_role", "within", "both", "error_um", "length_um")
SCALE = (1000000, 1000000, 1000000, 1, 1)


def cluster(values, counts):
    """Estimate a per-stitch mean via resampling whole contributing designs."""
    n = len(counts)
    if n == 0 or len(values) != n or min(counts) <= 0:
        raise ValueError("Missing contributors")
    rng = np.random.default_rng(1212)
    draws = rng.multinomial(n, np.full(n, 1 / n), 10000)
    samples = (draws @ values) / (draws @ counts)[:, None]
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return np.rint(
        np.stack([values.sum(0) / counts.sum(), lo, hi], 1) * np.array(SCALE)[:, None]
    ).astype(int)


def diff(q, a, v, b, w):
    left = q[v][a]
    right = q[w][b]
    return np.array([(left[k] or 0) - (right[k] or 0) for k in FIELDS], dtype=np.int64)


def compare(rows):
    table = []
    for label in ("all", "clean", "over"):
        blocks = [
            [
                q
                for q in r["pairs"]
                if q["subset"] == "other"
                and (
                    label == "all"
                    or (q["aligned"]["shared"]["reference_um"] <= 3000)
                    == (label == "clean")
                )
            ]
            for r in rows
        ]
        blocks = [b for b in blocks if b]
        counts = np.array(list(map(len, blocks)))
        if not blocks:
            continue
        for a, v, b, w in TESTS:
            values = np.stack(
                [sum(diff(q, a, v, b, w) for q in block) for block in blocks]
            )
            for i, (field, (mean, lo, hi)) in enumerate(
                zip(FIELDS, cluster(values, counts), strict=True)
            ):
                if field == "length_um" and not {a, b} <= set(METHODS[-2:]):
                    continue
                table.append(
                    {
                        "subset": label,
                        "method": a,
                        "view": v,
                        "control": b,
                        "control_view": w,
                        "designs": len(blocks),
                        "gathers": int(counts.sum()),
                        "metric": field,
                        "mean": int(mean),
                        "lo": int(lo),
                        "hi": int(hi),
                        "positive": int(sum(values[:, i] > 0)),
                        "negative": int(sum(values[:, i] < 0)),
                    }
                )
    return table


def run(probe, out):
    files = sealed(probe, "all")
    meta = read(probe / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["code"] != digest(Path(__file__).with_name("probe_receiver_context.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or files["all/summary.csv"] != digest(probe / "all/summary.csv")
    ):
        raise ValueError("Wrong probe")
    rows = [checked(probe, files, i) for i in range(1, 501)]
    if sum(r["count"] for r in rows) != 14266 or summary(rows)[0]["gathers"] != 2592:
        raise ValueError("Incomplete cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(probe / "all/done.json"),
            "seed": 1212,
            "draws": 10000,
        },
    )
    write(out / "contrasts.csv", compare(rows))
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "output": digest(out / "contrasts.csv"),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("probe", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
