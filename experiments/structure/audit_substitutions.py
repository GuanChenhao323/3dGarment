"""Separate S38 ranking errors, domain violations and displacement at fixed cap."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import read

from experiments.structure import grade_substitutions as g
from sewable.gen.stitch_program import compact

m = g.model
RECEIPT = "cc30bc623a555168a96d79d301b82c740e077e8ca8a737848513a089adb0a4fd"


def mandatory(paired):
    names, links, presence, counts = g.x.training(paired, 10000)
    index = {p: j for j, p in enumerate(names)}
    return [
        (a, b)
        for j, (a, b) in enumerate(links)
        if counts[presence[:, index[a]] & presence[:, index[b]], j].min() > 0
    ]


def violation(obj, required):
    s, c = g.x.unpack(obj)
    omitted = any(a in s and b in s and not c[a, b] for a, b in required)
    isolated = bool(s - set().union(*(set(k) for k in c)))
    return int(omitted), int(isolated)


def diagnose(r, pools, added, required, method):
    star = list(map(compact, pools["star"]))
    order = list(map(compact, added))
    issues = [violation(obj, required) for obj in added]
    if not order:
        raise ValueError("No new alternative")
    counts = {
        "n": 1,
        "omitted_first": issues[0][0],
        "isolated_first": issues[0][1],
        "new_candidates": len(added),
        "omitted": sum(x[0] for x in issues),
    }
    if not r["novel"]:
        return counts
    hits = set(r["membership"][method])
    fresh = [k for k in order if k in hits]
    if set(order) & set(star):
        raise ValueError("Duplicate")
    top = next((k for k, x in zip(order, issues, strict=True) if not x[0]), None)
    keep = star + order[: g.graphs.BUDGET - len(star)]
    if not set(keep) <= set(star + list(map(compact, pools[method]))):
        raise ValueError("Not evaluated")
    base = r["diagnosis"]["star"]
    counts.update(
        fresh=int(bool(fresh)),
        fresh_omitted=int(
            bool(fresh) and all(issues[order.index(k)][0] for k in fresh)
        ),
        filtered_first=int(top in hits),
        only_extra=int(not base["graph"] and bool(fresh)),
        displaced_hit=int(base["graph"] and not hits),
        retained=len(keep),
    )
    for k in ("graph", "oriented", "exact", "kind", "common"):
        counts["keep_" + k] = int(
            any(r["assisted"][t][k] for t in keep if t in r["assisted"])
        )
        if counts["keep_" + k] < base[k]:
            raise ValueError("Lost retained success")
    return counts


def run(features, root, paired, refs, published):
    private(root)
    inputs = []
    for name, h, protocol in (
        (g.STUDY, RECEIPT, g.protocol(features, paired, refs)),
        (m.STUDY, g.DRAW, m.protocol(paired, features)),
        (g.prior.model.STUDY, g.prior.DRAW, g.prior.model.protocol(paired)),
        (g.graphs.STUDY, g.prior.prior.DRAW, g.graphs.protocol(paired)),
    ):
        v = g.graphs.verify(root / name, h)
        if read(v[0] / "protocol.json") != protocol:
            raise ValueError("Protocol mismatch")
        inputs.append(v)
    required = mandatory(paired)
    grouped = {
        (tag, method): Counter() for tag in ("all", "novel") for method in m.METHODS
    }
    records = []
    for i in range(1, 501):
        r, new, a, b = [checked(*v, i) for v in inputs]
        key = f"case_{i:03d}.json"
        if (
            r["input"][:3] != [v[1][key] for v in inputs[1:]]
            or new["input"] != r["input"][1:3]
        ):
            raise ValueError("Input mismatch")
        records.append(r)
        pools = m.pools(new, g.prior.choices(a, b)["star"])
        for method in m.METHODS:
            row = diagnose(
                r,
                pools,
                [new["graphs"][j] for j in new["ranking"][method]],
                required,
                method,
            )
            grouped["all", method].update(
                {
                    k: row[k]
                    for k in (
                        "n",
                        "omitted_first",
                        "isolated_first",
                        "new_candidates",
                        "omitted",
                    )
                }
            )
            if r["novel"]:
                grouped["novel", method].update(row)
    for name, table in g.tables(records).items():
        if render(table) != (inputs[0][0] / "all" / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Source report drift")
    for tag in ("all", "novel"):
        blob = render(
            [
                {
                    "method": method,
                    "required_pairs": len(required),
                    **grouped[tag, method],
                }
                for method in m.METHODS
            ]
        )
        if (
            published
            and blob != Path("reports", f"substitute_audit_{tag}.csv").read_bytes()
        ):
            raise ValueError("Audit drift")
        print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
