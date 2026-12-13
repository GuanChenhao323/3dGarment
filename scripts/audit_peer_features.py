"""Measure request and projection changes on the old fixed scalar hulls."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_gather_peers import confirmed
from predict_inverse_gather import prior
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_gather_peers import MODES

from sewable.gen.stitch_program import compact, expand

ACTIVE = ("scalar", *MODES)
TESTS = [("peers", k) for k in ("single", "shuffled", "scalar")] + [
    (m, m + "_shift") for m in MODES
]


def scopes(item):
    if item["modal"]:
        return ["modal"]
    ss = item["scores"]
    hard = abs(ss["before_equal_hull"]) > 3
    strict = abs(ss["before_all_hull"]) > 3
    if strict and not hard:
        raise ValueError("Invalid interval nesting")
    return ["other", "outside" if hard else "inside"] + (
        ["global_out"] if strict else []
    )


def case(base, old, past, hull, src):
    d = base["independent"]["drawing"]
    if d["status"] != "ok" or not past["graph"]:
        if hull["items"] or src["shifted"]:
            raise ValueError("Unexpected request")
        return []
    if past["graph"] != src["graph"]:
        raise ValueError("Affinity changed")
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    targets = confirmed(
        old["proof"]["independent"]["initial"]["ops"],
        expand(obj, past["rules"]["peers"]),
    )
    rules = {
        "scalar": past["rules"]["peers"],
        **src["rules"],
        **{m + "_shift": v for m, v in src["shifted"].items()},
    }
    solved = {"scalar": past["solutions"]["peers"], **src["solutions"]}
    patterns = {
        m: restore(p, **ev["step"]) if ev["status"] == "ok" else None
        for m, ev in solved.items()
    }
    rows = []
    for (slot, t), v in zip(targets.items(), hull["items"], strict=True):
        anchor = tuple(t[1])
        length = p.edge(anchor).length()
        errors = {}
        for m, codes in rules.items():
            c = codes[slot]
            if c[:2] != past["rules"]["peers"][slot][:2]:
                raise ValueError("Different role")
            errors[m] = float(length * (1 / c[2] - 1 / t[3]))
        if (
            abs(errors["scalar"] - v["scores"]["peers_point"]) > 1e-7
            or (round(t[3], 5) == 1.1) != v["modal"]
        ):
            raise ValueError("Changed address")
        final = {
            m: int(q is not None and residual(q, t) <= 3) for m, q in patterns.items()
        }
        rows.append(
            {"slot": slot, "scopes": scopes(v), "error": errors, "final": final}
        )
    return rows


def summarize(rows):
    results = []
    pairs = []
    for scope, expected in (
        ("other", 711),
        ("outside", 353),
        ("inside", 358),
        ("global_out", 191),
        ("modal", 117),
    ):
        z = [(r["rank"], v) for r in rows for v in r["items"] if scope in v["scopes"]]
        if len(rows) == 500 and len(z) != expected:
            raise ValueError("Changed subset")
        if not z:
            continue
        ids = np.unique([i for i, _ in z], return_inverse=True)[1]
        n = int(ids.max()) + 1
        weights = np.random.default_rng(1212).multinomial(n, np.ones(n) / n, 10000)
        denom = weights @ np.bincount(ids)
        meta = {"n": len(rows), "subset": scope, "seams": len(z), "designs": n}
        stats = {}
        for m in z[0][1]["error"]:
            x = np.array([v["error"][m] for _, v in z])
            stats[m] = {"hit": (abs(x) <= 3).astype(int), "mae": abs(x)}
            if m in ACTIVE:
                stats[m]["pass"] = np.array([v["final"][m] for _, v in z])
            results.append(
                {
                    **meta,
                    "method": m,
                    "hits": int(stats[m]["hit"].sum()),
                    "mae_um": round(1000 * abs(x).mean()),
                    "bias_um": round(1000 * x.mean()),
                    "passes": int(stats[m]["pass"].sum()) if m in ACTIVE else -1,
                }
            )
        for a, b in TESTS:
            for metric in stats[b]:
                change = stats[a][metric] - stats[b][metric]
                scale = 1000 if metric == "mae" else 1000000
                lo, hi = np.percentile(
                    (weights @ np.bincount(ids, weights=change)) / denom, [2.5, 97.5]
                )
                pairs.append(
                    {
                        **meta,
                        "method": a,
                        "control": b,
                        "metric": metric,
                        "higher": int((change > 0).sum()),
                        "lower": int((change < 0).sum()),
                        "delta": round(scale * change.mean()),
                        "lo": round(scale * lo),
                        "hi": round(scale * hi),
                    }
                )
    return {"summary.csv": results, "pairs.csv": pairs}


def run(base, baseline, original, hull, pred, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    _, of = inputs(baseline, "all", "grade_receiver")
    pm, pf = inputs(original, "all", "predict_gather_peers")
    _, hf = inputs(hull, "all", "audit_gather_peers")
    sm, sf = inputs(pred, part, "predict_peer_features")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or sm["small"]
        or len(sf) != n
        or sm["graph"] != pm["fit"]
        or not sm["base"] == pm["base"] == digest(base / "all/done.json")
    ):
        raise ValueError("Unpaired sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_gather_peers",
                    "predict_peer_features",
                    "audit_gather_peers",
                    "score_stitch_program",
                    "free_boundary_lengths",
                    "draw_port_stream",
                    "compare_vertex_transfer",
                    "direct_gather_mode",
                )
            ),
            "base": sm["base"],
            "baseline": digest(baseline / "all/done.json"),
            "original": digest(original / "all/done.json"),
            "hull": digest(hull / "all/done.json"),
            "prediction": digest(pred / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    rows = []
    files = {}
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        b, o, p, h, s = [
            checked(root, seal, i)
            for root, seal in (
                (base, bf),
                (baseline, of),
                (original, pf),
                (hull, hf),
                (pred, sf),
            )
        ]
        if not o["input"] == s["base"] == p["base"] == bf[f.name]:
            raise ValueError("Different drawing")
        row = {
            "rank": i,
            "source": stamp,
            "input": sf[f.name],
            "items": case(b, o, p, h, s),
        }
        record_json(f, row)
        rows.append(row)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "original", "hull", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
