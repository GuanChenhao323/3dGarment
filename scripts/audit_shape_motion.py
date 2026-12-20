"""Inspect large vertex motions in the initial decoder, without releasing contours."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_local_shape_prior import BLIND, GRADE
from fit_stitch_address_table import config
from local_shape_prior import SEED, catalog, keys, shrink, train, unit
from plan_conditional_links import private
from predict_stitch_program import digest


def signed(x):
    return (x[:, 0] @ np.roll(x[:, 1], -1) - x[:, 1] @ np.roll(x[:, 0], -1)) / 2


def explain(p, q, options, tables):
    x = np.asarray(p["verts"], float)
    y = np.asarray(q["verts"], float)
    a, r = unit(x)
    u, z = unit(y)
    if not np.allclose(x.mean(0), y.mean(0), rtol=0, atol=1e-7) or abs(z - r) > 1e-7:
        raise ValueError("Scale drift")
    peak = round(float(np.abs(x - y).sum(1).max()) * 1000)
    out = {
        "peak": peak,
        "flipped": int(signed(a) * signed(u) < 0),
        "points": len(x),
        "rms": round(1000 * r),
    }
    if peak <= 100000:
        return out
    for idx in (1, 0):
        key, starts = options[idx]
        if key not in tables[idx]:
            continue
        bank = tables[idx][key]
        ys = []
        nearest = []
        for j in starts:
            t = np.roll(a, -j, axis=0)
            nearest.append(
                float(np.sqrt(np.min(np.mean(np.sum((bank - t) ** 2, -1), -1))))
            )
            ys.append(np.roll(shrink(t, bank), j, axis=0))
        v, scale = unit(np.mean(ys, axis=0))
        if not np.allclose(v, u, atol=1e-7, rtol=0):
            raise ValueError("Projection changed")
        return {
            **out,
            "role": idx,
            "bank": len(bank),
            "starts": len(starts),
            "nearest": round(min(nearest), 6),
            "restore": round(1 / scale, 6),
        }
    raise ValueError("Unsupported panel moved")


def run(root, paired, published):
    private(root)
    files = []
    for name, script, h in (*BLIND, GRADE):
        path = root / name
        meta, idx = inputs(path, "all", script)
        if (
            digest(path / "all/done.json") != h
            or "train" in meta
            and meta["train"] != config(paired)
        ):
            raise ValueError("Archive changed")
        files.append(idx)
    bank = catalog(train(paired))
    records = []
    panels = []
    for i in range(1, 501):
        d, v, g = [
            checked(root / name, idx, i)
            for (name, _, _), idx in zip((*BLIND, GRADE), files, strict=True)
        ]
        e = d["entries"][d["runs"][SEED]["original"]]
        obj = d["drawings"][e["draft"]]["geometry"]
        role = v["drawings"]["role"]["geometry"]
        rows = [
            explain(p, q, options, bank)
            for (p, options), q in zip(
                keys(obj, e["rules"]), role["panels"], strict=True
            )
        ]
        panels.extend(rows)
        peak = max(x["peak"] for x in rows)
        a, b = (g["scores"][k] for k in ("free", "role"))
        if b["peak_um"] != peak:
            raise ValueError("Different peak")
        records.append(
            {
                "peak": peak,
                "unseen": g["unseen"],
                "flips": sum(x["flipped"] for x in rows),
                **{
                    k: b[k] - a[k]
                    for k in (
                        "complete",
                        "full_rule",
                        "feasible",
                        "cut_fail",
                        "iou_ppm",
                        "f1_ppm",
                    )
                },
            }
        )
    worst = max(panels, key=lambda x: x["peak"])
    print("largest motion diagnostic", worst)
    print(
        "panel quantiles (um)",
        np.percentile([r["peak"] for r in panels], [50, 90, 95, 99, 100]),
    )
    table = []
    for lo, hi in ((-1, 10000), (10000, 50000), (50000, 100000), (100000, 1000000)):
        selected = [r for r in records if lo < r["peak"] <= hi]
        p = [x for x in panels if lo < x["peak"] <= hi]
        sums = Counter()
        for r in selected:
            sums.update(r)
        table.append(
            {
                "peak_at_most_um": hi,
                "panels": len(p),
                "panel_flips": sum(x["flipped"] for x in p),
                "designs": len(selected),
                **{
                    k: sums[k]
                    for k in (
                        "unseen",
                        "complete",
                        "full_rule",
                        "feasible",
                        "cut_fail",
                        "iou_ppm",
                        "f1_ppm",
                    )
                },
            }
        )
    if sum(x["designs"] for x in table) != 500 or sum(
        x["panels"] for x in table
    ) != len(panels):
        raise ValueError("Unbinned designs")
    name = "shapemotion_counts.csv"
    f = root / "shape_prior_report/all" / name
    data = render(table)
    if not published and not f.exists():
        with f.open("xb") as stream:
            stream.write(data)
    if (
        f.read_bytes() != data
        or published
        and (Path("reports") / name).read_bytes() != data
    ):
        raise ValueError("Drift")
    print(name, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
