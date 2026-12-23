"""Diagnose shape-assignment switches without changing the independent matcher."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference

from experiments.structure import grade_port_drift as previous
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

base = previous.base
g = previous.g
selector = previous.selector
STUDY = selector.STUDY + "_switch"
SPEC = Path("docs/port-switch.md")
PRIOR = "54027dc9201a9f8082fde26f7542680c32e6a9c47decdc715726a0c5eaf46152"
EPS = 1e-8


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": PRIOR,
        "parent": previous.protocol(features, paired, refs),
    }


def switch(a, b, cost, distance):
    left = sorted(set(a.items()) - set(b.items()))
    right = sorted(set(b.items()) - set(a.items()))
    n = len(left)
    if not n or n != len(right):
        raise ValueError("Expected changed assignment with same cardinality")
    excess = []
    for i, (old, new) in enumerate(((left, right), (right, left))):
        x = sum(cost(i, *e) for e in new) - sum(cost(i, *e) for e in old)
        if x < -EPS:
            raise ValueError("Nonoptimal assignment")
        excess.append(max(0, x))
    swapped = set(a) != set(b) or set(a.values()) != set(b.values())
    dup = not swapped and all(distance(t, b[p]) <= EPS for p, t in left)
    d, e = excess
    return {
        "replaced": n,
        "set_change": int(swapped),
        "target_duplicate": int(dup),
        "raw_tie": int(d <= EPS),
        "post_tie": int(e <= EPS),
        "small": int(max(d, e) <= n),
        "raw_excess_um": round(d * 1000),
        "post_excess_um": round(e * 1000),
        "raw_per_um": round(d * 1000 / n),
        "post_per_um": round(e * 1000 / n),
    }


def diagnose(p, q, gt, expected):
    x, y, t = [metrics._geoms(o, 2.0, "centroid") for o in (p, q, gt)]
    first, second = [metrics._match_geoms(d, t, None) for d in (x, y)]
    a, b = [{k: v for k, v, _ in z["pairs"]} for z in (first, second)]
    shapes = [{u.name: u.samples for u in d} for d in (x, y, t)]

    def cost(i, u, v):
        return metrics.chamfer_2d(shapes[i][u], shapes[2][v])

    def distance(u, v):
        return metrics.chamfer_2d(shapes[2][u], shapes[2][v])

    raw, edge, panel, final = [
        round(1e6 * metrics.stitch_f1(o, gt, matching=link)["f1"])
        for o, link in [(p, first), (q, first), (p, second), (q, second)]
    ]
    if previous.allocation(raw, edge, final) != {
        k: v for k, v in expected.items() if k != "panel_swap"
    }:
        raise ValueError("Previous F1 changed")
    return {
        **switch(a, b, cost, distance),
        "net": final - raw,
        "edge_first": edge - raw,
        "panel_last": final - edge,
        "panel_first": panel - raw,
        "edge_last": final - panel,
    }


def rows(features, root, paired, refs, ids):
    src = selector.archives(features, root, paired)
    prior = g.sp.verify(root / previous.STUDY, PRIOR)
    if read(prior[0] / "protocol.json") != previous.protocol(features, paired, refs):
        raise ValueError("Protocol changed")
    truth = cohort(paired, refs)
    for i in ids:
        r = checked(*prior, i)
        z = {}
        if r["probe"]:
            p, q = selector.inputs(src, i)
            gt, _ = reference(truth[i - 1])
            for k, v in r["probe"].items():
                z[k] = diagnose(p, q[k], gt, v)
        yield {"rank": i, "input": prior[1][f"case_{i:03d}.json"], "scores": z}


def tables(result):
    if len(result) != 500:
        raise ValueError("Incomplete cohort")
    counts = []
    for arm in ("program", "equal"):
        for sign in (-1, 1):
            v = [
                r["scores"][arm]
                for r in result
                if arm in r["scores"] and r["scores"][arm]["net"] * sign > 0
            ]
            counts.append(
                {
                    "arm": arm,
                    "sign": sign,
                    "n": len(result),
                    "changed": len(v),
                    **{k: sum(x[k] for x in v) for k in v[0]},
                    "min_post_um": min(x["post_per_um"] for x in v),
                    "max_post_um": max(x["post_per_um"] for x in v),
                }
            )
    return {"port_switch.csv": counts}


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not first and not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
