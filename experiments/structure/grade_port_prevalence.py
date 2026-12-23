"""Grade training-preference controls and bound every scalar correction of S74."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import neighborhood_exact as prev
from experiments.structure import port_prevalence as src
from sewable.gen.stitch_program import compact

base = src.base
g = prev.g
STUDY = src.STUDY + "_grade"
PRED = "d13c82bfecc33b6444477d5927b1a1ac0c01ad02e5fe531a294a61f0030c33c8"
PRIOR = "bd7ca7b40512d72c78f19f6c4c997356bf93add9f9ab35c296041f0d8a38232e"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "parent": src.protocol(features, paired),
        "checker": prev.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR],
    }


def interval(scores, means, target):
    lower, upper = Fraction(0), Fraction(1)
    for x, y in zip(scores, means, strict=True):
        d = means[target] - y
        b = scores[target] - x
        if d > 0:
            upper = min(upper, Fraction(b, d))
        elif d < 0:
            lower = max(lower, Fraction(b, d))
        elif b < 0:
            return None
        if lower > upper:
            return None
    return [[t.numerator, t.denominator] for t in (lower, upper)]


def evidence(hits, raw, means, original, old, selected):
    if not any(hits):
        return None, dict.fromkeys(
            (
                "available",
                "possible",
                "s74_miss",
                "reversal",
                "recovered",
                "s73_miss",
                "prior_win",
                "residual_win",
                "neither",
                "only_prior",
                "only_residual",
                "both",
            ),
            0,
        )
    if len({(raw[i], means[i]) for i, z in enumerate(hits) if z}) != 1:
        raise ValueError("Isomorphic target scores differ")
    t = hits.index(1)
    bounds = interval(raw, means, t)
    if not bounds and any(hits[j] for j in (original, selected)):
        raise ValueError("Bound contradicted")

    def better(j):
        return raw[t] - means[t] > raw[j] - means[j]

    a = means[t] > means[old]
    b = better(old)
    reversed_order = int(
        not hits[original] and better(original) and raw[t] < raw[original]
    )
    return bounds, {
        "available": 1,
        "possible": int(bool(bounds)),
        "s74_miss": 1 - hits[original],
        "reversal": reversed_order,
        "recovered": reversed_order * hits[selected],
        "s73_miss": 1 - hits[old],
        "prior_win": a * (1 - hits[old]),
        "residual_win": b * (1 - hits[old]),
        "neither": int(not a and not b) * (1 - hits[old]),
        "only_prior": int(a and not b) * (1 - hits[old]),
        "only_residual": int(b and not a) * (1 - hits[old]),
        "both": int(a and b) * (1 - hits[old]),
    }


def rows(features, root, paired, refs, ids):
    new = g.sp.verify(root / src.STUDY, PRED)
    old = g.sp.verify(root / src.src.STUDY, src.PRED)
    grades = g.sp.verify(root / prev.STUDY, PRIOR)
    if read(new[0] / "protocol.json") != src.protocol(features, paired) or read(
        grades[0] / "protocol.json"
    ) != prev.protocol(features, paired, refs):
        raise ValueError("Source drift")
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        a, b, c = [checked(*v, i) for v in (new, old, grades)]
        if a["input"] != old[1][f] or c["input"][0] != a["input"]:
            raise ValueError("Wrong assembly list")
        cat = prev.Refined()
        t = cat.index(
            prev.selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        v = b["items"]
        keys = [cat.index(prev.selected.layout.layout(x["plan"])) for x in v]
        h = [int(k[0] == t[0]) for k in keys]
        y = [x["scores"]["neighborhood"] for x in v]
        j = b["picked"]["neighborhood"]
        k = b["old"]
        control = c["scores"]["neighborhood"]
        if (max(h), h[j], h[k], int(keys[j] == t), int(keys[k] == t)) != tuple(
            control[e] for e in ("available", "graph", "old", "contour", "old_contour")
        ):
            raise ValueError("Baseline drift")
        bounds, counts = evidence(h, y, a["priors"], j, k, a["picked"]["residual"])
        scores = {}
        for name, u in {**a["picked"], "neighborhood": j, "old": k}.items():
            scores[name] = {
                "graph": h[u],
                "contour": int(keys[u] == t),
                "gain74": h[u] * (1 - h[j]),
                "loss74": h[j] * (1 - h[u]),
                "gain73": h[u] * (1 - h[k]),
                "loss73": h[k] * (1 - h[u]),
                "changed": int(keys[u][0] != keys[j][0]),
            }
        yield {
            "rank": i,
            "input": [new[1][f], grades[1][f]],
            "scores": scores,
            "counts": counts,
            "interval": bounds,
            "novel": c["novel"],
            "unseen": c["unseen"],
        }


def tables(result):
    out = []
    bound = []
    for tag, n in g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        for m in ("old", "neighborhood", *src.ARMS):
            v = [r["scores"][m] for r in part]
            out.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{j: sum(t[j] for t in v) for j in v[0]},
                }
            )
        bound.append(
            {
                "support": tag,
                "n": n,
                **{k: sum(x["counts"][k] for x in part) for k in part[0]["counts"]},
            }
        )
    lut = {(x["support"], x["method"]): x for x in out}
    r = lut["novel", "residual"]["graph"]
    advance = int(
        r > lut["novel", "shift_residual"]["graph"]
        and r >= lut["novel", "old"]["graph"] + 2
        and all(
            lut["all", "residual"][k] >= lut["all", "old"][k]
            for k in ("graph", "contour")
        )
    )
    return {
        "port_prevalence.csv": out,
        "port_prevalence_bound.csv": bound,
        "port_prevalence_gate.csv": [
            {
                "advance": advance,
                "stop_scalar": int(
                    next(z for z in bound if z["support"] == "novel")["possible"] < 6
                ),
            }
        ],
    }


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
    if not any(r["scores"] for r in result):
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
