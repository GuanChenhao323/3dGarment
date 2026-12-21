"""Measure anonymous graph recall and exact support under independent recombination."""

import argparse
import json
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from stitch_topology import structure

from experiments.structure import contact_instructions as later
from experiments.structure import evaluate_contact_programs as order
from experiments.structure import evaluate_walk as base
from experiments.structure import recombine_contacts as model
from sewable.gen.stitch_program import compact

STUDY = model.STUDY + "/grade"
DRAW = "ff574e2d9e6a9f189c91a8abbf08f03aa3e882b8af5c220f94f48c49678a38ac"
SCORES = order.model.GRADE
FIELDS = ("panel_count", "simple", "graph", "roster", "named")
BUDGET = 200000
x = model.x


def degrees(names, votes):
    possible = sorted(names)
    mandatory = {p for p, opts in names.items() if 0 not in dict(opts)}
    return possible, mandatory


def witness(target, mapping, names, votes):
    panels, links = target
    a, b = degrees(names, votes)
    chosen = set(mapping.values())
    return (
        set(mapping) == panels
        and len(chosen) == len(panels)
        and b <= chosen <= set(a)
        and all(
            links[p, q] in model.allowed(votes, mapping[p], mapping[q])
            for p, q in combinations_with_replacement(sorted(panels), 2)
        )
    )


def members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask -= bit


def search(target, names, votes, limit=BUDGET):
    """An exact embedding into optional slots. A timeout never implies absence."""
    nodes, links = target
    items = sorted(nodes)
    slots, required = degrees(names, votes)
    if not len(required) <= len(items) <= len(slots):
        return {"status": "absent", "nodes": 0}
    if witness(target, {p: p for p in items}, names, votes):
        return {"status": "found", "nodes": 0, "map": {p: p for p in items}}
    must = sum(1 << i for i, p in enumerate(slots) if p in required)
    colors = [[links[model.pair(p, q)] for q in items] for p in items]
    allowed = [[model.allowed(votes, p, q) for q in slots] for p in slots]
    compat = []
    for j, row in enumerate(allowed):
        masks = {}
        for k, values in enumerate(row):
            if k != j:
                for color in values:
                    masks[color] = masks.get(color, 0) | (1 << k)
        compat.append(masks)
    domains = {}
    for i, row in enumerate(colors):
        needs = Counter(v for k, v in enumerate(row) if k != i)
        domains[i] = sum(
            1 << j
            for j, opt in enumerate(compat)
            if row[i] in allowed[j][j]
            and all(opt.get(v, 0).bit_count() >= n for v, n in needs.items())
        )
    used = 0

    def dfs(domain, unfilled):
        nonlocal used
        if used >= limit:
            raise TimeoutError
        used += 1
        if not domain:
            return {} if not unfilled else None
        union = 0
        for mask in domain.values():
            if not mask:
                return None
            union |= mask
        if unfilled & ~union or union.bit_count() < len(domain):
            return None
        i = min(domain, key=lambda u: (domain[u].bit_count(), -sum(colors[u]), u))
        for j in sorted(members(domain[i]), key=lambda j: (slots[j] != items[i], j)):
            child = {}
            for k, mask in domain.items():
                if k == i:
                    continue
                d = mask & compat[j].get(colors[i][k], 0)
                if not d:
                    break
                child[k] = d
            else:
                a = dfs(child, unfilled & ~(1 << j))
                if a is not None:
                    a[items[i]] = slots[j]
                    return a
        return None

    try:
        a = dfs(domains, must)
    except TimeoutError:
        return {"status": "unknown", "nodes": used}
    if a is None:
        return {"status": "absent", "nodes": used}
    if not witness(target, a, names, votes):
        raise ValueError("Invalid embedding")
    return {"status": "found", "nodes": used, "map": a}


def ceilings(target, originals):
    names, votes = model.fields(originals)
    fixed = []
    for roster in sorted({tuple(g["panels"]) for g in originals}):
        if len(roster) != len(target[0]):
            continue
        fixed.append(search(target, {p: [(1, 1)] for p in roster}, votes))
        if fixed[-1]["status"] == "found":
            break
    status = (
        "found"
        if any(r["status"] == "found" for r in fixed)
        else "unknown"
        if any(r["status"] == "unknown" for r in fixed)
        else "absent"
    )
    free = fixed[-1] if status == "found" else search(target, names, votes)
    if free["status"] == "found" and not witness(target, free["map"], names, votes):
        raise ValueError("Wrong free solution")
    p, c = target
    slots, must = degrees(names, votes)
    miss = len(p - set(slots))
    extra = len(must - p)
    # Count missing contact decisions only among available target slots.
    absent = required = repeat = 0
    for u, v in combinations_with_replacement(sorted(p & set(slots)), 2):
        opts = model.allowed(votes, u, v)
        if c[u, v] not in opts:
            if not c[u, v]:
                required += 1
            elif not max(opts):
                absent += 1
            else:
                repeat += 1
    counts = {
        "missing": miss,
        "extra": extra,
        "absent": absent,
        "required": required,
        "repeat": repeat,
    }
    if not any(counts.values()) and free["status"] != "found":
        raise ValueError("Missed identity")
    return {"fixed": status, "trials": fixed, "free": free, "counts": counts}


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "graph": SCORES,
        "order": later.GRADE,
        "reader": digest(Path(model.src.prev.__file__)),
        "parent": model.protocol(paired),
        "refs": digest(refs),
    }


def groups(r):
    o = r["original"]
    return {
        "original": o,
        **{m: o + r[m]["fresh"] for m in ("fixed", "free")},
        **{
            m + "_first": [r[m]["first"]] if r[m]["first"] else []
            for m in ("fixed", "free")
        },
    }


def rows(root, paired, refs, ids):
    verify = model.verify
    archive = verify(root / model.STUDY, DRAW)
    inputs = verify(root / model.src.model.STUDY / "execute", model.src.GEN)
    grades = verify(root / model.src.model.STUDY / "grade", SCORES)
    orders = verify(root / order.model.STUDY / "grade", later.GRADE)
    old = verify(root / order.model.STUDY / "execute", order.BLIND)
    if read(archive[0] / "protocol.json") != model.protocol(paired) or any(
        read(d / "protocol.json")["refs"] != digest(refs) for d, _ in (grades, orders)
    ):
        raise ValueError("Source mismatch")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        r, p, g, a, b = [checked(*v, i) for v in (archive, inputs, grades, orders, old)]
        if (
            r["input"] != inputs[1][key]
            or g["input"] != r["input"]
            or a["input"] != old[1][key]
            or b["input"] != r["input"]
            or r["original"] != model.pool(p)
            or any(a[t] != g[t] for t in ("novel", "unseen", "group"))
        ):
            raise ValueError("Unpaired proposals")
        target = x.sizes(structure(json.loads(truth[i - 1]["geometry_text"])))
        coupled = p["graphs"]["combined"]["coupled"]
        baseline = x.unpack(coupled)
        cache = {}

        def assess(obj, cache=cache, target=target, baseline=baseline):
            k = compact(obj)
            if k not in cache:
                cache[k] = model.src.prev.assess(x.unpack(obj), target, baseline)
            return cache[k]

        first = assess(coupled)
        if (
            first != g["data"]["combined"]["scores"]["coupled"]
            or first["graph"] != a["scores"]["coupled"]["incidence"]
        ):
            raise ValueError("Baseline mismatch")
        data = {"coupled": [coupled], **groups(r)}
        j = i % 500 + 1
        shift = groups(checked(*archive, j))
        for m in ("fixed", "free"):
            data[m + "_shift"] = shift[m]
        hits = {}
        stats = {}
        for m, graphs in data.items():
            values = [assess(v) for v in graphs]
            hits[m] = [j for j, v in enumerate(values) if v["graph"]]
            stats[m] = {
                "size": len(graphs),
                **{t: int(any(v[t] for v in values)) for t in FIELDS},
            }
        if any(
            stats["original"][k] != v
            for k, v in g["union"]["spatial"].items()
            if k in stats["original"]
        ):
            raise ValueError("Different union")
        limit = ceilings(target, r["original"])
        if (hits["fixed"] and limit["fixed"] != "found") or (
            hits["free"] and limit["free"]["status"] != "found"
        ):
            raise ValueError("Missed known solution")
        yield {
            "rank": i,
            "input": archive[1][key],
            "shift": archive[1][f"case_{j:03d}.json"],
            "hits": hits,
            "scores": stats,
            "capacity": limit,
            "stops": {m: r[m]["truncated"] for m in ("fixed", "free")},
            "earlier": {
                t: first[t] for t in ("panel_error", "partner_error", "repeat_error")
            },
            "order": a["scores"]["coupled"],
            **{k: g[k] for k in ("novel", "unseen", "group")},
        }


def tables(result):
    summary = []
    capacity = []
    path = []
    missing = []
    for tag, n in SUPPORT.items():
        rows = [v for v in result if tag == "all" or v[tag]]
        if len(rows) != n:
            raise ValueError("Cohort drift")
        for m in rows[0]["scores"]:
            values = [r["scores"][m] for r in rows]
            summary.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(v[k] for v in values) for k in values[0]},
                    "gain": sum(
                        r["scores"][m]["graph"] and not r["scores"]["original"]["graph"]
                        for r in rows
                    ),
                    "loss": sum(
                        r["scores"]["original"]["graph"] and not r["scores"][m]["graph"]
                        for r in rows
                    ),
                }
            )
        path.append(
            {
                "support": tag,
                "n": n,
                **{k: sum(v["earlier"][k] for v in rows) for k in rows[0]["earlier"]},
                **{
                    k: sum(v["order"][k] for v in rows)
                    for k in (
                        "incidence",
                        "oriented",
                        "exact",
                        "kind",
                        "direction",
                        "full",
                        "common",
                    )
                },
            }
        )
        for m in ("fixed", "free"):
            z = Counter(
                v["capacity"]["fixed"]
                if m == "fixed"
                else v["capacity"]["free"]["status"]
                for v in rows
            )
            capacity.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: z[k] for k in ("found", "absent", "unknown")},
                    "truncated": sum(v["stops"][m] for v in rows),
                    "gain": z["found"]
                    - sum(r["scores"]["original"]["graph"] for r in rows),
                }
            )
        blocked = [
            r["capacity"]["counts"]
            for r in rows
            if r["capacity"]["free"]["status"] == "absent"
        ]
        miss = {"support": tag, "n": len(blocked)}
        for k in ("missing", "extra", "absent", "required", "repeat"):
            miss[k] = sum(v[k] for v in blocked)
            miss[k + "_designs"] = sum(bool(v[k]) for v in blocked)
        miss["roster_only"] = sum(
            not (v["absent"] + v["required"] + v["repeat"]) for v in blocked
        )
        miss["contact_only"] = sum(not (v["missing"] + v["extra"]) for v in blocked)
        missing.append(miss)
    return {
        "recombined_graphs.csv": summary,
        "recombined_capacity.csv": capacity,
        "recombined_path.csv": path,
        "recombined_missing.csv": missing,
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, refs)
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
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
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
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
