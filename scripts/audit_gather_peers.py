"""Counterfactual convex hulls for inverse ratios on the original donor addresses."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_gather_peers import auc, confirmed
from predict_gather_peers import (
    BLIND,
    backbone,
    heads,
    load,
    predict,
    prior,
    receiver,
    verify,
)
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_shared_lengths import groups
from train_gather_peers import EPS, HIGH, LOW

from sewable.gen.stitch_program import compact, expand


class Capture:
    def __init__(self, head):
        self.head = head
        self.values = {}

    def __call__(self, x, g, m, p):
        if m != "peers":
            raise ValueError("Only instrument peers")
        for label, mode in (("before", "single"), ("permuted", "shuffled")):
            self.values[label] = self.head(x, g, mode, p)[0].clamp(LOW, HIGH).tolist()
        return self.head(x, g, m, p)


def best(values, u):
    if not len(values):
        raise ValueError("Empty pool")
    return min(max(min(values), u), max(values))


def measure(slots, values, truth, sizes):
    methods = {k: dict(zip(slots, v, strict=True)) for k, v in values.items()}
    rows = []
    for i, u in truth.items():
        same = [j for j, v in truth.items() if abs(v - u) <= EPS]
        row = {"modal": round(1 / u, 5) == 1.1, "degree": len(same), "scores": {}}
        for k, z in methods.items():
            if k == "permuted" or k == "peers":
                pool = {"point": z[i]}
            else:
                peers = [z[j] for j in same]
                pool = {
                    "point": z[i],
                    "mean": np.mean(peers),
                    "equal_hull": best(peers, u),
                    "all_hull": best(list(z.values()), u),
                }
            for arm, pred in pool.items():
                row["scores"][k + "_" + arm] = float((pred - u) * sizes[i])
        rows.append(row)
    return rows


def audit(b, o, v, grade, raw):
    d = b["independent"]["drawing"]
    if d["status"] != "ok" or not v["graph"]:
        if grade["local"]["peers"]["eligible"]:
            raise ValueError("Dropped match")
        return []
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = expand(obj, v["rules"]["peers"])
    targets = confirmed(o["proof"]["independent"]["initial"]["ops"], ops)
    slots = v["graph"]["slots"]
    scores = {
        **raw,
        **{m: [1 / v["rules"][m][i][2] for i in slots] for m in ("single", "peers")},
    }
    items = measure(
        slots,
        scores,
        {i: 1 / t[3] for i, t in targets.items()},
        {i: p.edge(tuple(t[1])).length() for i, t in targets.items()},
    )
    for m in ("single", "peers"):
        z = [r["scores"][m + "_point"] for r in items if not r["modal"]]
        count = grade["local"][m]
        if (
            len(z) != count["eligible"]
            or sum(abs(x) <= 3 for x in z) != count["within"]
        ):
            raise ValueError("Changed hits")
    return items


def summarize(rows):
    totals = []
    ranks = []
    for tag, g in groups(rows):
        for selection in ("other", "repeated", "modal"):
            z = [
                (r["rank"], v)
                for r in g
                for v in r["items"]
                if v["modal"] == (selection == "modal")
                and (selection != "repeated" or v["degree"] > 1)
            ]
            if not z:
                continue
            ids = np.unique([i for i, v in z], return_inverse=True)[1]
            n = int(ids.max()) + 1
            weights = np.random.default_rng(1212).multinomial(n, np.ones(n) / n, 10000)
            den = weights @ np.bincount(ids)
            for key in sorted(z[0][1]["scores"]):
                k, arm = key.split("_", 1)
                ref = k if k in ("single", "before") else "before"
                e = np.array([v["scores"][key] for i, v in z])
                b = np.array([v["scores"][ref + "_point"] for i, v in z])
                delta = (abs(e) <= 3).astype(int) - (abs(b) <= 3).astype(int)
                lo, hi = np.percentile(
                    (weights @ np.bincount(ids, weights=delta)) / den, [2.5, 97.5]
                )
                totals.append(
                    {
                        "n": len(g),
                        "support": tag,
                        "subset": selection,
                        "method": k,
                        "rule": arm,
                        "baseline": ref,
                        "designs": n,
                        "seams": len(z),
                        "within": int(sum(abs(e) <= 3)),
                        "gain": int(sum(delta > 0)),
                        "loss": int(sum(delta < 0)),
                        "lo_ppm": round(1e6 * lo),
                        "hi_ppm": round(1e6 * hi),
                        "mae_um": round(1000 * abs(e).mean()),
                        "low": int(sum(e < -3)),
                        "high": int(sum(e > 3)),
                    }
                )
        pairs = [v for r in g for v in r["links"]]
        if not pairs:
            continue
        for j, m in enumerate(("learned", "permuted", "point_gap"), 1):

            def score(data, j=j):
                return auc([v[0] for v in data], [v[j] for v in data])

            vals = [score(r["links"]) for r in g if r["links"]]
            within = [v for v in vals if v >= 0]
            ranks.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    "pairs": len(pairs),
                    "designs": len(vals),
                    "pooled_ppm": score(pairs),
                    "mixed": len(within),
                    "macro_ppm": round(float(np.mean(within))) if within else -1,
                }
            )
    return {"summary.csv": totals, "ranks.csv": ranks}


def run(
    features,
    data,
    serial,
    plain,
    relations,
    blind,
    coordinates,
    base,
    baseline,
    fit,
    pred,
    grade,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    n = 8 if first else 500
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, small = receiver(coordinates, cfg, plain, relations, False)
    models, tiny = load(fit, cfg, plain, relations, False)
    model = models["peers"]
    classifier = heads(relations, plain, cfg)
    meta, files = prior(base)
    _, of = inputs(baseline, "all", "grade_receiver")
    pm, pf = inputs(pred, part, "predict_gather_peers")
    gm, gf = inputs(grade, part, "grade_gather_peers")
    paths = read(blind / "prefix/paths.json")
    orig = verify(blind, BLIND)["prefix"]
    if (
        small
        or tiny
        or not out.resolve().is_relative_to(Path.home().resolve())
        or not meta["paired"] == pm["paired"] == cfg["paired"]
        or pm["fit"] != digest(fit / "done.json")
        or pm["blind"] != digest(blind / "done.json")
        or gm["pred"] != digest(pred / "protocol.json")
        or gm["baseline"] != digest(baseline / "all/done.json")
        or pm["base"] != digest(base / "all/done.json")
        or meta["fit"] != digest(coordinates / "done.json")
    ):
        raise ValueError("Wrong inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "predict_gather_peers",
                    "grade_gather_peers",
                    "train_gather_peers",
                    "compare_vertex_transfer",
                    "direct_gather_mode",
                    "score_stitch_program",
                    "draw_port_stream",
                )
            ),
            "input": digest(grade / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(grade / part / "done.json")},
    )
    rows = []
    seals = {}
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        b, o, v, s = [
            checked(root, seal, i)
            for root, seal in ((base, files), (baseline, of), (pred, pf), (grade, gf))
        ]
        if not files[f.name] == o["input"] == v["base"] or s["input"] != pf[f.name]:
            raise ValueError("Unpaired case")
        capture = Capture(model)
        models["peers"] = capture
        rules, graph = predict(
            net,
            x[i - 1 : i],
            classifier,
            layers["independent"],
            models,
            orig[i - 1],
            paths[i - 1],
            b,
        )
        if rules != v["rules"] or graph != v["graph"]:
            raise ValueError("Peer replay changed")
        items = audit(b, o, v, s, capture.values)
        row = {
            "source": stamp,
            "rank": i,
            "input": gf[f.name],
            "items": items,
            "unseen": s["unseen"],
            "links": s["links"],
        }
        record_json(f, row)
        seals[f.name] = digest(f)
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, seals, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "blind",
        "coordinates",
        "base",
        "baseline",
        "fit",
        "pred",
        "grade",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
