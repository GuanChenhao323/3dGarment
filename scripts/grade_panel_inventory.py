"""Measure coverage of local contacts and errors before connecting matching inventories."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from ordered_correspondence import PARENT
from ordered_drawings import ARCHIVES, E, G, relative
from paired8_transfer import load_sources
from paired_program_peers import archive, operations
from panel_inventory import LEVELS, MODES, PLAN, Library, inventories, load
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

INDEX = "89a0e4d644ad62ca10e4adf3bd332ae48306e6b4795c84e5571a5b22f041bafe"
METHODS = ("typed", G, E)
SUBSETS = (("all", 500), ("unseen", 111), ("novel", 42))


def libraries(bank):
    return {k: Library(bank["rows"][k]) for k in MODES}


def support(bank, pools, truth):
    out = {}
    for k, v in truth.items():
        ids = [bank["tokens"][k].get(t, -1) for t in v]
        out[k] = pools[k].cover(Counter(ids))
        out[k]["ids"] = ids
    for i, k in enumerate(LEVELS):
        for j, q in enumerate(LEVELS):
            if (i & j) == i:
                for f in ("complete", "identical", "one", "two"):
                    if out[k][f] < out[q][f] or out[k][f] < out["named_" + q][f]:
                        raise ValueError("Impossible support relation")
    return out


def compare(actual, target, stages):
    result = {}
    for k in LEVELS:
        a = Counter(actual[k]) if actual is not None else Counter()
        b = Counter(target[k])
        miss = (b - a).total()
        extra = (a - b).total()
        recovered = int(not (miss or extra))
        if stages[k] and not recovered:
            raise ValueError("A global match requires compatible panels")
        result[k] = {
            "missing": miss,
            "extra": extra,
            "inventory": recovered,
            "graph": stages[k],
            "wiring": recovered - stages[k],
            "panel_count": int(a.total() == b.total()),
            "one_change": int(max(miss, extra) == 1),
        }
    return result


def evaluate(d, texts, r, p, old, bank, pools):
    target = inventories(
        annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
    )
    availability = support(bank, pools, target)
    trials = {"typed": inventories(annotated(named(p), ops=p["operations"]))}
    for method in (G, E):
        arm, policy = method.split("_")
        item = d["drawings"][arm]
        if "invalid" in item:
            trials[method] = None
        else:
            data = structure(json.loads(texts[arm]))
            seq = relative(data, operations(item, policy))
            trials[method] = inventories(annotated(data, ops=seq))
    return {
        "panels": len(target[LEVELS[0]]),
        "support": availability,
        "scores": {k: compare(v, target, old["results"][k]) for k, v in trials.items()},
    }


def tables(rows):
    capacity = []
    recovery = []
    for sub, n in SUBSETS:
        g = [r for r in rows if sub == "all" or r[sub]]
        if len(g) != n:
            raise ValueError("Different development split")
        panels = sum(r["panels"] for r in g)
        for k in MODES:
            a = [r["support"][k] for r in g]
            capacity.append(
                {
                    "subset": sub,
                    "level": k,
                    "n": n,
                    "panels": panels,
                    **{
                        f: sum(x[f] for x in a)
                        for f in ("missing", "complete", "identical", "one", "two")
                    },
                }
            )
        for m in METHODS:
            for k in LEVELS:
                a = [r["scores"][m][k] for r in g]
                recovery.append(
                    {
                        "subset": sub,
                        "method": m,
                        "level": k,
                        "n": n,
                        "panels": panels,
                        **{f: sum(x[f] for x in a) for f in a[0]},
                        "supported_misses": sum(
                            r["support"][k]["complete"] * (1 - x["inventory"])
                            for r, x in zip(g, a, strict=True)
                        ),
                    }
                )
    return {"inventory_capacity.csv": capacity, "inventory_generation.csv": recovery}


def run(val, adr, paired, refs, root, first, published):
    hashes, source, _, cases, texts, truth = load_sources(val, adr, refs)
    bank = load(paired, root)
    old = root / "ordered_drawings"
    prev, of = inputs(old, "all", "ordered_drawings")
    name, script, h = ARCHIVES[1]
    typed = root / name
    _, tf = inputs(typed, "all", script)
    out = root / "inventory_grade"
    train = set(bank["ids"])
    if (
        digest(root / "panel_inventory/all/done.json") != INDEX
        or digest(old / "all/done.json") != PARENT
        or digest(typed / "all/done.json") != h
        or prev["refs"] != digest(refs)
        or prev["drawings"] != hashes
        or any(c["design_id"] in train for c in cases)
    ):
        raise ValueError("Different comparison")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "bank": INDEX,
        "ordered": PARENT,
        "typed": h,
        "helpers": {
            **prev["helpers"],
            **signature(
                ("panel_inventory", "ordered_drawings", "ordered_correspondence")
            ),
        },
    }
    if published:
        rec, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if rec != stamp or any(
            r["input"] != of[f"case_{i:03d}.json"] for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive changed")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Table changed")
        print("Reproduced inventory tables")
        return
    pools = libraries(bank)

    def one(i, name):
        d, _, s = source(i)
        p = checked(typed, tf, i)["original"]
        b = checked(old, of, i)
        if b["input"][0] != s or b["input"][2] != tf[name]:
            raise ValueError("Different drawings")
        return {
            "input": of[name],
            "unseen": b["unseen"],
            "novel": b["novel"],
            "group": b["group"],
            **evaluate(
                d,
                {a: t[i - 1] for a, t in texts.items()},
                truth[i - 1],
                p,
                b,
                bank,
                pools,
            ),
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
