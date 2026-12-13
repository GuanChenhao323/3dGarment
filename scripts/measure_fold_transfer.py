"""Follow fixed directed gathers through prediction, closure and projection."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_drawn_amounts import MODELS
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

STAGES = ("request", "closed", "solved")
TESTS = (("multi", "coarse"), ("multi", "shift"), ("multi", "base"), ("coarse", "base"))


def trace(a, d, b):
    block = b["paths"]["plain"]
    e = block["entries"][block["owners"]["separate"]]
    if not a["facts"]:
        return []
    out = [{"slot": j, "other": other, "values": {}} for j, _, _, other in a["facts"]]
    for k, m in enumerate(MODELS):
        owner = d["owners"].get(m, "base")
        entry = e if owner == "base" else d["entries"][owner]
        geom = entry["drawing"]["geometry"]
        p = parse_output(compact(geom), "geometry")[0]
        q = restore(p, **entry["solution"]["step"])
        for (j, u, donor, _), row in zip(a["facts"], out, strict=True):
            r = entry["rules"][j]
            inv = 1 / r[2]
            if abs(inv - a["plans"][k][j]) > 1e-10:
                raise ValueError("Changed amount")
            s = geom["stitches"][j]
            edges = tuple(s[r[1]]), tuple(s[1 - r[1]])
            z = [donor * abs(inv - u)]
            for pattern in (p, q):
                x, y = (pattern.edge(ref).length() for ref in edges)
                z.append(seam_line_residual("gather", x, y, 1 / u))
            if not np.isfinite(z).all():
                raise ValueError("Invalid residual")
            row["values"][m] = z
    return out


def summarize(g, group, subset):
    eligible = [[a for a in x["seams"] if subset == "all" or a["other"]] for x in g]
    units = [v for v in eligible if v]
    if not units:
        return [], []
    base = {
        "support": group,
        "subset": subset,
        "n": len(g),
        "designs": len(units),
        "seams": sum(map(len, units)),
    }
    values = [
        np.array([[r["values"][k] for k in MODELS] for r in unit]) for unit in units
    ]
    v = np.concatenate(values)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite")
    hits = v <= 3
    totals = []
    contrasts = []
    for j, m in enumerate(MODELS):
        out = {**base, "method": m}
        for i, s in enumerate(STAGES):
            out[s] = int(hits[:, j, i].sum())
            out[s + "_um"] = round(1000 * v[:, j, i].mean())
        out["retained"] = int((hits[:, j, 0] & hits[:, j, 2]).sum())
        out["all_solved"] = sum(int((x[:, j, 2] <= 3).all()) for x in values)
        totals.append(out)
    by_design = np.stack([np.stack(((x <= 3).sum(0), x.sum(0)), -1) for x in values])
    sizes = np.array([len(x) for x in values])
    rng = np.random.default_rng(1212)
    weights = rng.multinomial(
        len(sizes), np.full(len(sizes), 1 / len(sizes)), size=10000
    )
    for a, b in TESTS:
        j, k = MODELS.index(a), MODELS.index(b)
        delta = (by_design[:, j] - by_design[:, k]).reshape(len(sizes), -1)
        sample = (weights @ delta) / (weights @ sizes)[:, None]
        lo, hi = np.percentile(sample, [2.5, 97.5], axis=0)
        mean = delta.sum(0) / len(v)
        for i, s in enumerate(STAGES):
            change = hits[:, j, i].astype(int) - hits[:, k, i].astype(int)
            contrasts.append(
                {
                    **base,
                    "method": a,
                    "control": b,
                    "metric": s,
                    "gain": int((change == 1).sum()),
                    "loss": int((change == -1).sum()),
                    **{
                        name + suffix: round(scale * w[2 * i + col])
                        for name, w in (("mean", mean), ("lo", lo), ("hi", hi))
                        for col, scale, suffix in ((0, 1e6, "_ppm"), (1, 1000, "_um"))
                    },
                }
            )
    return totals, contrasts


def run(exchange, draw, base, grade, out, first):
    roots = (exchange, draw, base, grade)
    names = (
        "exchange_drawn_amounts",
        "draw_fold_bands",
        "draw_signed_feed",
        "grade_signed_feed",
    )
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if not out.resolve().is_relative_to(Path.home().resolve()) or meta[0]["inputs"][
        1:3
    ] != [digest(p / "all/done.json") for p in (draw, base)]:
        raise ValueError("Changed sources")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (*names, "free_boundary_lengths", "score_stitch_program")
            ),
            "inputs": [digest(p / "all/done.json") for p in roots],
            "stages": list(STAGES),
            "seed": 1212,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        a, d, b, g = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
        hh = [ff[f] for ff in h]
        if a["input"][1:3] != hh[1:3] or a["input"][4] != hh[3]:
            raise ValueError("Wrong design")
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            "unseen": g["unseen"],
            "seams": trace(a, d, b),
        }
        record_json(out / f, row)
        rows.append(row)
        files[f] = digest(out / f)
    result = {"transfer.csv": [], "pairs.csv": []}
    for group, g in [
        ("total", rows),
        ("seen", [v for v in rows if not v["unseen"]]),
        ("unseen", [v for v in rows if v["unseen"]]),
    ]:
        for subset in ("all", "other"):
            t, c = summarize(g, group, subset)
            result["transfer.csv"].extend(t)
            result["pairs.csv"].extend(c)
    finish(out, "first" if first else "all", files, {} if first else result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("exchange", "draw", "base", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
