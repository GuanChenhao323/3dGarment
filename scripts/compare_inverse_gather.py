"""Design-clustered evaluation of the two tolerance decisions at matched nonmodal donors."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from summarize_visual_mates import write
from train_inverse_gather import GRID, choose

NAMES = ("median", "window", "independent", "program_fixed")
FIELDS = ("within", "expected", "error_um")


def observations(t, target, ratios):
    d = t["donor_mm"]
    mass = np.asarray(t["weights"])
    if any(ratios[k] != r for k, r in choose(mass, d).items()):
        raise ValueError("Decision does not maximize specified utility")
    vals = []
    for k in NAMES:
        u = 1 / ratios[k]
        error = d * abs(u - 1 / target)
        vals.append(
            [
                int(error <= 3),
                float(mass[d * np.abs(GRID - u) <= 3 + 1e-10].sum()),
                round(error * 1000),
            ]
        )
    if vals[0][1] > vals[1][1] + 1e-9:
        raise ValueError("Inferior predicted utility")
    return np.array(vals)


def inspect(base, old, pred):
    if not pred["trace"]:
        return []
    truth = old["proof"]["independent"]["initial"]["ops"]
    lookup = {pair(*o[1:3]): o for o in truth}
    stitches = base["independent"]["drawing"]["geometry"]["stitches"]
    records = []
    for t in pred["trace"]:
        j = t["index"]
        a, b, _ = stitches[j]
        op = lookup.get(pair(a, b))
        if (
            not op
            or op[0] != "gather"
            or round(op[3], 5) == 1.1
            or tuple(op[1]) != tuple(stitches[j][t["side"]])
        ):
            continue
        ratios = {}
        for m in NAMES:
            c = (pred if m in ("median", "window") else base)["rules"][m][j]
            if c[:2] != ["gather", t["side"]]:
                raise ValueError("Role change")
            ratios[m] = c[2]
        records.append(observations(t, op[3], ratios))
    return records


def compare(blocks):
    # Design resampling, per-seam estimand. Keep related seams in the same draw.
    counts = np.array([len(r) for r in blocks])
    if len(counts) == 0 or counts.min() <= 0:
        raise ValueError("Empty block")
    y = np.stack([np.sum(r, axis=0) for r in blocks])
    n = len(blocks)
    draws = np.random.default_rng(1212).multinomial(n, np.full(n, 1 / n), 10000)
    boot = (draws @ y.reshape(n, -1) / (draws @ counts)[:, None]).reshape(
        -1, len(NAMES), len(FIELDS)
    )
    table = []
    means = y.sum(0) / counts.sum()
    for a, b in [(k, None) for k in range(len(NAMES))] + [(1, k) for k in (0, 2, 3)]:
        estimate = means[a] - (means[b] if b is not None else 0)
        samples = boot[:, a] - (boot[:, b] if b is not None else 0)
        lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
        for i, field in enumerate(FIELDS):
            factor = 1 if field == "error_um" else 1000000
            table.append(
                {
                    "method": NAMES[a],
                    "control": NAMES[b] if b is not None else "",
                    "metric": field,
                    "designs": n,
                    "n": int(counts.sum()),
                    "mean": round(estimate[i] * factor),
                    "lo": round(lo[i] * factor),
                    "hi": round(hi[i] * factor),
                }
            )
    return table


def run(base, baseline, pred, out):
    b, bf = prior(base)
    old, gf = inputs(baseline, "all", "grade_receiver")
    cfg = read(pred / "protocol.json")
    pf = sealed(pred, "all")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg["small"]
        or cfg["base"] != digest(base / "all/done.json")
        or old["input"] != digest(base / "protocol.json")
        or cfg["paired"] != b["paired"]
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["code"] != digest(Path(__file__).with_name("predict_inverse_gather.py"))
        or len(pf) != 500
    ):
        raise ValueError("Wrong cohort")
    blocks = []
    for i in range(1, 501):
        f = f"case_{i:03d}.json"
        r = checked(pred, pf, i)
        g = checked(baseline, gf, i)
        if r["base"] != bf[f] or g["input"] != bf[f]:
            raise ValueError("Archive mismatch")
        v = inspect(checked(base, bf, i), g, r)
        baseline_counts = g["diag"]["independent"]["by"]["independent"]
        if (
            len(v) != baseline_counts["eligible"]
            or sum(item[2, 0] for item in v) != baseline_counts["within"]
        ):
            raise ValueError("Changed matched donors")
        if v:
            blocks.append(v)
    if sum(map(len, blocks)) != 711:
        raise ValueError("Denominator mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "pred": digest(pred / "all/done.json"),
            "baseline": digest(baseline / "all/done.json"),
            "base": digest(base / "all/done.json"),
            "helpers": signature(
                (
                    "train_inverse_gather",
                    "predict_inverse_gather",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "grade_stitch_vertex",
                    "compare_visible_repairs",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    write(out / "summary.csv", compare(blocks))
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "summary": digest(out / "summary.csv"),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "pred", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
