"""Veto motion comparable to the distance between predicted panels."""

import argparse
from itertools import combinations
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import accept_port_projection as policy
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

base = policy.base
draw = policy.draw
STUDY = policy.STUDY + "_drift"
SPEC = Path("docs/port-drift.md")
FIRST = "61b10eb7458e39d502067a656c0040d8cd08f5392a5a7f98b3467d4a1066b3a8"


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": policy.protocol(features, paired),
        "metrics": digest(Path(metrics.__file__)),
        "prior": FIRST,
    }


def risk(drift, dist):
    return [
        (a, b)
        for (a, b), gap in dist.items()
        if drift[a] + drift[b] > 0 and drift[a] + drift[b] >= gap
    ]


def assess(p, q):
    x, y = [
        {g.name: g.samples for g in metrics._geoms(v, 2.0, "centroid")} for v in (p, q)
    ]
    if set(x) != set(y):
        raise ValueError("Missing panel")
    d = {k: metrics.chamfer_2d(x[k], y[k]) for k in x}
    pairs = {
        (a, b): metrics.chamfer_2d(x[a], x[b]) for a, b in combinations(sorted(x), 2)
    }
    bad = risk(d, pairs)
    return {
        "take": not bad,
        "pairs": [
            [a, b, round(1000 * d[a]), round(1000 * d[b]), round(1000 * pairs[a, b])]
            for a, b in bad
        ],
    }


def archives(features, root, paired):
    sources = draw.archives(root, features, paired)
    for name, h, spec in [
        (draw.STUDY, policy.LATE, draw.protocol(features, paired)),
        (policy.STUDY, FIRST, policy.protocol(features, paired)),
    ]:
        f = root / name
        if digest(f / "all/done.json") != h or read(f / "protocol.json") != spec:
            raise ValueError("Parent drift")
        base.check(f, "all")
        sources.append((f, read(f / "all/done.json")["files"]))
    return sources


def inputs(src, i):
    hashes, entry, plan, codes = draw.inputs(src[:3], i)
    late = checked(*src[3], i)
    prior = checked(*src[4], i)
    key = f"case_{i:03d}.json"
    if late["input"] != hashes or prior["input"] != [*hashes, src[3][1][key]]:
        raise ValueError("Wrong panel parent")
    p = policy.parse_output(compact(entry["geometry"]), "geometry")[0]
    sol = entry["solutions"].copy()
    v = late["result"]
    if "owner" not in v:
        sol["program"] = v["program"]
    elif v["owner"] == "equal":
        sol["program"] = sol["equal"]
    elif v["owner"] != "plain" or codes != plan["operations"]:
        raise ValueError("Different commands")
    q = {
        k: policy.restore(p, **s["step"])
        for k, s in sol.items()
        if prior["choices"]["late"][k]["take"]["complete"]
    }
    return p, q


def run(features, root, paired, first, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    spec = protocol(features, paired)
    if first and not published:
        record_json(out / "protocol.json", spec)
    if read(out / "protocol.json") != spec:
        raise ValueError("Changed protocol")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    src = archives(features, root, paired)
    files = {}
    for i in PILOT if first else range(1, 501):
        f = out / f"case_{i:03d}.json"
        p, q = inputs(src, i)
        choices = {}
        for k, v in q.items():
            choices[k] = assess(p, v)
        row = {
            "rank": i,
            "input": src[-1][1][f.name],
            "source": digest(out / "protocol.json"),
            "choices": choices,
        }
        if published or (not first and i in PILOT):
            if read(f) != row:
                raise ValueError("Different prediction")
        else:
            record_json(f, row)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
