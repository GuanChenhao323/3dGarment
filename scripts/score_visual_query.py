"""Blind comparison of autoregressive panel topology, then image drawing fidelity."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_metric_evidence import exact
from predict_stitch_program import digest, read, record_json
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

ARMS = ("plain", "pooled", "query")
KEYS = (
    "valid",
    "limit",
    "generation_rejected",
    "panel_count",
    "multiset",
    "ordered",
    "seam_count",
    "exact",
    "novel",
)
FULL = ("complete", "iou_ppm", "f1_ppm")


def metrics(d, truth, keys):
    v = dict.fromkeys(KEYS, 0)
    if d["status"] in ("limit", "generation_rejected"):
        v[d["status"]] = 1
        return v
    if d["status"] != "ok":
        raise ValueError("Unexpected generation outcome")
    sizes, seams = structure(d["geometry"])
    target, pairs = truth
    key = contour_key(sizes, seams)
    v.update(
        valid=1,
        panel_count=int(len(sizes) == len(target)),
        multiset=int(sorted(sizes.values()) == sorted(target.values())),
        ordered=int(list(sizes.values()) == list(target.values())),
        seam_count=int(len(seams) == len(pairs)),
        exact=int(key == contour_key(*truth)),
        novel=int(key not in keys),
    )
    return v


def fidelity(d, gt, truth):
    if d["status"] != "ok":
        return dict.fromkeys(FULL, 0)
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    shape = panel_iou_cd(p, gt)
    f = stitch_f1(p, gt, matching=shape)
    c, info = intent_transfer(p, gt, truth, matching=shape)
    ops = matched_ops(c)
    if info["n_declared"] or not len(ops) == info["n_gt_match"] <= f["tp"]:
        raise ValueError("Invalid reference transfer")
    return {
        "complete": int(len(ops) == len(p.stitches) == len(gt.stitches) > 0),
        "iou_ppm": round(1e6 * shape["iou_mean"]),
        "f1_ppm": round(1e6 * f["f1"]),
    }


def summarize(rows, full):
    table = []
    effects = []
    cols = KEYS + (FULL if full else ())
    for tag, g in groups(rows):
        n = len(g)
        for m in ARMS:
            if any(
                sum(v[m][k] for k in KEYS[:3]) != 1
                or v[m]["exact"] > v[m]["multiset"]
                or (v[m]["exact"] and v["unseen"] != v[m]["novel"])
                for v in g
            ):
                raise ValueError("Inconsistent graph metrics")
            totals = {k: sum(x[m][k] for x in g) for k in cols}
            for k in ("iou_ppm", "f1_ppm") if full else ():
                totals[k] = round(totals[k] / n)
            table.append(dict(support=tag, n=n, method=m, **totals))
        for a, b in (("query", "pooled"), ("query", "plain"), ("pooled", "plain")):
            delta = np.array(
                [
                    [
                        (r[a][m] - r[b][m]) / (1e6 if m.endswith("_ppm") else 1)
                        for m in cols
                    ]
                    for r in g
                ]
            )
            for key, z, (mu, lo, hi) in zip(
                cols, delta.T, interval(delta), strict=True
            ):
                w, l = int(sum(z > 0)), int(sum(z < 0))
                effects.append(
                    {
                        "support": tag,
                        "n": n,
                        "method": a,
                        "control": b,
                        "metric": key,
                        "higher": w,
                        "lower": l,
                        "tied": n - w - l,
                        "ppm": mu,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "sign_p_ppm": round(exact(w, l) * 1000000),
                    }
                )
    return table, effects


def run(paired, refs, serial, grade, pred, baseline, query, out, full):
    from score_serial_plain import sources

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, keys, pairs, unseen = sources(paired, refs, serial, grade, pred)
    ctrl = read(query / "protocol.json")
    if (
        ctrl["code"] != digest(Path(__file__).with_name("predict_visual_query.py"))
        or ctrl["helpers"] != signature(ctrl["helpers"])
        or ctrl["base"] != digest(pred / "sealed.json")
        or read(baseline / "protocol.json")["source"] != digest(pred / "done.json")
    ):
        raise ValueError("Different baseline")
    draws = {"plain": [d for d, _ in pairs]}
    for m in ARMS[1:]:
        meta = read(query / m / "sealed.json")
        if (
            meta["mode"] != m
            or meta["source"] != digest(query / "protocol.json")
            or any(
                digest(query / m / k) != meta["files"][k]
                for k in ("paths.json", "draw.json")
            )
        ):
            raise ValueError("Unsealed generator")
        draws[m] = read(query / m / "draw.json")
    if len(cases) not in (32, 500) or any(len(d) != len(cases) for d in draws.values()):
        raise ValueError("Changed cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "query": [digest(query / m / "sealed.json") for m in ARMS[1:]],
            "baseline": digest(baseline / "protocol.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "score_serial_plain",
                    "score_stitch_program",
                    "stitch_topology",
                    "summarize_visual_mates",
                    "solve_shared_lengths",
                    "audit_metric_evidence",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    folder = out / ("full" if full else "topology")
    folder.mkdir(exist_ok=True)
    rows = []
    seal = read(out / "topology/done.json") if full else None
    files = {}
    for i, c in enumerate(cases, 1):
        name = f"case_{i:03d}.json"
        path = folder / name
        base = read(baseline / name)
        if base["source"] != digest(grade / name) or base["rank"] != i:
            raise ValueError("Different control")
        if full and (
            seal["source"] != stamp
            or seal["files"][name] != digest(out / "topology" / name)
        ):
            raise ValueError("Changed topology record")
        if not path.exists():
            truth = structure(json.loads(c["geometry_text"]))
            v = {"rank": i, "unseen": unseen[i - 1], "source": stamp}
            if full:
                gt, decl = reference(c)
                pre = read(out / "topology" / name)
            cache = {}
            for m in ARMS:
                d = draws[m][i - 1]
                if d["rank"] != i:
                    raise ValueError("Unpaired drawing")
                z = metrics(d, truth, keys)
                if full:
                    if z != pre[m]:
                        raise ValueError("Different graph")
                    token = compact(d)
                    if token not in cache:
                        cache[token] = fidelity(d, gt, decl)
                    z.update(cache[token])
                v[m] = z
            raw = base["plain"]["raw"]
            if any(
                v["plain"][k] != raw[k]
                for k in ("valid", "exact", "novel") + (FULL if full else ())
            ):
                raise ValueError("Original score changed")
            record_json(path, v)
        row = read(path)
        if row["source"] != stamp or row["rank"] != i or row["unseen"] != unseen[i - 1]:
            raise ValueError("Wrong source")
        rows.append(row)
        files[name] = digest(path)
        if i % 50 == 0:
            print(folder.name, i, flush=True)
    table, contrasts = summarize(rows, full)
    write(folder / "summary.csv", table)
    write(folder / "contrasts.csv", contrasts)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", folder.name, len(rows), len(table), len(contrasts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "pred", "baseline", "query", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
