"""Find minimum panel substitutions for exact contours on a fixed sewing order."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, match, quality, rings
from audit_realized_graphs import named
from boundary_bundles import encode
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_positions as grade
from experiments.structure import evaluate_walk as base
from experiments.structure import free_positions as model
from sewable.gen.stitch_program import compact

STUDY = "position_support"
SPEC = Path("docs/free-position-support.md")
GRADED = "1e423d1bcb2f3bcd1a206cb96788e7fedf20bccc53a6bb0bae9c40717f94aecb"
OPTIONS = ("fixed", "pool", "training", "free")
INF = 10**6


def distances(mask):
    ids = [i for i, v in enumerate(mask) if v]
    if not ids:
        return (len(mask),)
    return tuple(
        b - a - 1 for a, b in zip(ids, ids[1:] + [ids[0] + len(mask)], strict=True)
    )


def witness(gaps, degree):
    if not degree:
        return (0,) * gaps[0]
    return tuple(v for n in gaps for v in (1,) + (0,) * n)


def correspondences(a, b, sizes):
    if len(a) != len(b) or Counter(v[2] for v in a.values()) != Counter(
        v[2] for v in b.values()
    ):
        return
    start = min(a)
    for root in b:
        if a[start][2] != b[root][2]:
            continue
        stack = [(start, root)]
        used = set()
        trace = {}
        full = True
        while stack:
            x, y = stack.pop()
            if x in trace:
                if trace[x] != y:
                    break
                continue
            if y in used:
                break
            su, cu, h, u = a[x]
            sv, cv, k, v = b[y]
            if h != k:
                break
            trace[x] = y
            used.add(y)
            stack.append((su, sv))
            if cu is not None:
                full = full and quality(u, v) == 4
                stack.append((cu, cv))
        else:
            if len(trace) != len(a):
                raise ValueError("Partial map")
            by_panel = defaultdict(list)
            for (p, i), y in sorted(trace.items()):
                n = sizes[y[0]]
                gap = n if i < 0 else (b[y][0][1] - y[1] - 1) % n
                by_panel[p].append(gap)
            yield full, {k: tuple(g) for k, g in by_panel.items()}


def attainable(original, candidates, truth):
    sizes = truth[0]
    left = rings(original, True)
    right = rings(truth, True)
    current = candidates["fixed"]
    outcomes = {(m, q): {} for m in OPTIONS for q in (False, True)}
    if len(left) == len(right):
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                for full, needs in correspondences(a, b, sizes):
                    for m in OPTIONS:
                        changes = {}
                        for p, g in needs.items():
                            src = next(iter(current[p]))
                            if distances(src) == g and (
                                m == "free" or src in candidates[m][p]
                            ):
                                continue
                            if m == "free":
                                best = witness(g, sum(src))
                            else:
                                best = min(
                                    (z for z in candidates[m][p] if distances(z) == g),
                                    default=None,
                                )
                                if best is None:
                                    break
                            changes[p] = best
                        else:
                            for q in (False, True) if full else (False,):
                                slot = outcomes[m, q]
                                if (i, j) not in slot or len(slot[i, j]) > len(changes):
                                    slot[i, j] = changes
    for (m, q), solutions in outcomes.items():
        target = None
        if solutions:
            cost = np.full((len(left), len(right)), INF)
            for pair, d in solutions.items():
                cost[pair] = len(d)
            a, b = linear_sum_assignment(cost)
            if cost[a, b].max() < INF:
                target = {}
                for pair in zip(a, b, strict=True):
                    target.update(solutions[pair])
                if len(target) != cost[a, b].sum():
                    raise ValueError("Repeated panel")
        yield m, q, target


def catalog(p):
    sizes, links = named(p)
    return encode(
        {
            "panels": [
                {"name": k, "edges": range(n)} for k, n in sorted(sizes.items())
            ],
            "stitches": links,
        }
    )


def labels(p):
    return annotated(named(p), ops=p["operations"])


def analyze(items, domain, truth, previous):
    options = {m: catalog(p) for m, p in items.items()}
    novel = {
        m: int(any(v not in domain[k] for k, v in z.items()))
        for m, z in options.items()
    }
    if novel["source"] != previous["new"]:
        raise ValueError("Wrong novelty cohort")
    orig = {k[0]: v for k, v in options["roles"].items() if len(k) == 1}
    candidates = {
        "fixed": {k: {v} for k, v in orig.items()},
        "pool": {k: {opt[k,] for opt in options.values()} for k in orig},
        "training": {
            k: {m for m in domain[k,] if m and sum(m) == sum(v)}
            or {options["source"][k,]}
            for k, v in orig.items()
        },
    }
    p = items["roles"]
    source = labels(p)
    expected = previous["scores"]["roles"]
    result = {}
    cache = {}
    for m, q, changes in attainable(source, candidates, truth):
        score = "full" if q else "oriented"
        if m == "free" and int(changes is not None) != expected[score]:
            raise ValueError("Unrestricted ceiling drift")
        if (
            m == "fixed"
            and int(changes is not None) != expected["common" if q else "exact"]
        ):
            raise ValueError("Original grade drift")
        if changes is not None:
            key = compact(changes)
            if key not in cache:
                v = model.rebind(p, {**orig, **changes})
                cache[key] = match(rings(labels(v), False), rings(truth, False))
            if cache[key] < (4 if q else 1):
                raise ValueError("Witness failed verification")
        result[m + ("_full" if q else "_exact")] = changes
    return result, novel


def rows(root, paired, refs, ids):
    catalog_data = model.prior.draw.atom.original(root, "all")
    domain = dict(zip(*vocabulary(catalog_data), strict=True))
    files = draw.archives(root, paired)
    folder = root / model.STUDY / "grade"
    gf = model.prior.check(folder, GRADED)
    truth = cohort(paired, refs)
    for i in ids:
        previous = checked(folder, gf, i)
        if previous["input"] != files[1][1][f"case_{i:03d}.json"]:
            raise ValueError("Wrong case")
        t = truth[i - 1]
        gold = annotated(
            structure(json.loads(t["geometry_text"])), truth=expected(*reference(t))
        )
        controls, novel = analyze(draw.plans(files, i), domain, gold, previous)
        yield {
            "rank": i,
            "input": gf[f"case_{i:03d}.json"],
            "witness": controls,
            "novelty": novel,
            "scores": previous["scores"],
            **{k: previous[k] for k in ("novel", "unseen", "new")},
        }


def tables(result):
    limits = []
    catalog_rows = []
    for tag, n in {**SUPPORT, "new": 89}.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Lost inputs")
        for k in ("exact", "full"):
            for m in OPTIONS:
                entries = [r["witness"][m + "_" + k] for r in sub]
                sizes = [len(v) for v in entries if v is not None]
                limits.append(
                    {
                        "support": tag,
                        "metric": k,
                        "method": m,
                        "n": n,
                        "available": len(sizes),
                        "same": sizes.count(0),
                        "one": sizes.count(1),
                        "multiple": sum(j > 1 for j in sizes),
                        "edits": sum(sizes),
                    }
                )
        for m in grade.METHODS:
            changed = [r["scores"][m] for r in sub if r["novelty"][m]]
            catalog_rows.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    "outside": len(changed),
                    **{
                        k: sum(v[k] for v in changed)
                        for k in ("oriented", "exact", "full", "common")
                    },
                }
            )
    return {"position_support.csv": limits, "position_novelty.csv": catalog_rows}


def run(root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid replay")
    folder = root / model.STUDY / "grade"
    base.check(folder, "all")
    if read(folder / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Source mismatch")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": draw.protocol(paired),
        "grade": GRADED,
        "refs": digest(refs),
    }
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
