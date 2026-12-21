"""Keep the highest scoring representative of each unlabeled panel multigraph."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import certify_port_graphs as cert
from experiments.structure import selected_structures as topology

base = cert.base
model = cert.model
STUDY = model.STUDY + "/classes"
SPEC = Path("docs/port-graph-classes.md")
PILOT_ID = "aa456b608384d726e415a1ca3c34252ceffcaeb3c818b942a34de56f44cdad2c"


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "engine": cert.protocol(features, paired),
        "pilot": PILOT_ID,
        "keys": [
            digest(Path(x.__file__))
            for x in (topology, topology.graphs, topology.layout)
        ],
    }


def identify(v, catalog):
    return catalog.index(topology.layout.layout(v["plan"]))


def filter_list(plans, catalog):
    seen = set()
    take = []
    for j, v in enumerate(plans):
        graph, _ = identify(v, catalog)
        if graph in seen:
            continue
        take.append(j)
        seen.add(graph)
        if len(take) == 4:
            break
    return take


def extend(initial, lookup):
    catalog = topology.Catalog()
    original = initial["plans"]
    plans = original
    stopped = initial["stop"]
    exhausted = not stopped and len(original) < 4
    picked = filter_list(plans, catalog)
    counts = [initial["nodes"]]
    for size in (8, 16, 32, 64):
        if stopped or exhausted or len(picked) == 4:
            break
        more, nodes, stopped = lookup(size)
        if more[: len(plans)] != plans:
            raise ValueError("Changed ranking")
        counts.append(nodes)
        plans = more
        exhausted = not stopped and len(plans) < size
        picked = filter_list(plans, catalog)
    a = {identify(v, catalog) for v in original}
    b = {identify(plans[j], catalog) for j in picked}
    if not {x for x, _ in a} <= {x for x, _ in b} or len(b) != len(picked):
        raise ValueError("Dropped distinct graph")
    z = {
        "named_count": len(original),
        "named_graphs": len({x for x, _ in a}),
        "named_contours": len(a),
        "unique_graphs": len(b),
        "lost_contours": len(a - b),
        "added_contours": len(b - a),
        "duplicated": int(len({x for x, _ in a}) < len(original)),
        "lost_variant": int(bool(a - b)),
        "incomplete": int(len(b) < 4),
        "node_limit": int(stopped),
        "exhausted": int(exhausted),
        "name_limit": int(len(b) < 4 and len(plans) == 64),
        "returned": len(plans),
        "used": picked[-1] + 1 if len(picked) == 4 else len(plans),
        "nodes": sum(counts),
        "gap_nano": original[-1]["integer"] - plans[picked[-1]]["integer"]
        if len(b) == 4
        else 0,
    }
    if z["gap_nano"] < 0 or (original and picked[0] != 0):
        raise ValueError("Wrong score order")
    return {"keep": picked, "plans": plans, "counts": counts, "stats": z}


def expand(model_data, i, bank, typed, initial):
    opts, raw, f, y = model_data
    x = raw[i]

    def more(size):
        results, n, stop = cert.search.search(f, x, y[i], k=size)
        plans = []
        for score, ids in results:
            plan = model.assemble([opts[j] for j in ids], bank, typed)
            plans.append(
                {"integer": score, "score": round(float(x[ids].sum()), 8), "plan": plan}
            )
        if len({cert.graph(v["plan"]) for v in plans}) != len(plans):
            raise ValueError("Repeated named graph")
        return plans, n, stop

    return extend(initial, more)


def summarize(result):
    rows = []
    for m in model.ARMS:
        v = [r["menus"][m]["stats"] for r in result]
        rows.append(
            {
                "method": m,
                "n": len(v),
                **{k: sum(x[k] for x in v) for k in v[0]},
                "max_used": max(x["used"] for x in v),
            }
        )
    return rows


def archives(root, features, paired):
    folder = root / cert.STUDY
    if digest(folder / "first/done.json") != PILOT_ID or read(
        folder / "protocol.json"
    ) != cert.protocol(features, paired):
        raise ValueError("S63 drift")
    return topology.g.sp.verify(folder, digest(folder / "all/done.json"))


def run(features, root, paired, tower, cells, first, published):
    private(root)
    src = archives(root, features, paired)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first and not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    ids = PILOT if first else range(1, 501)
    bank, models = model.fit(features, paired, tower, cells, 10000)
    compiled = {}
    for m, (opts, x, _) in models.items():
        factors = cert.search.factorize(opts)
        x = x[[i - 1 for i in ids]]
        compiled[m] = (opts, x, factors, cert.search.prices(x, factors))
    files = {}
    result = []
    for pos, i in enumerate(ids):
        f = out / f"case_{i:03d}.json"
        p = checked(*src, i)
        obj = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "input": src[1][f.name],
            "menus": {
                m: expand(compiled[m], pos, bank, m == "typed", p["menus"][m])
                for m in model.ARMS
            },
        }
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Replay drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(obj)
        if i % 50 == 0:
            print(i, flush=True)
    table = summarize(result)
    name = f"port_classes_{part}.csv"
    if not published:
        finish(out, part, files, {name: table})
    if render(table) != (out / part / name).read_bytes() or (
        published and render(table) != Path("reports", name).read_bytes()
    ):
        raise ValueError("Report drift")
    print(table, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(label, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
