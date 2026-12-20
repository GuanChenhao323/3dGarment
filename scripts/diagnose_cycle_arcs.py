"""Change the length inputs, preserving roles and one full correspondence per design."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, quality, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_contour_amounts import Pool, addresses, load_fit
from grade_cycle_options import PRED, nearest
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_cycle_options import FIT, READERS, key_for
from predict_stitch_program import digest
from scipy.optimize import linear_sum_assignment
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import structure

PLAN = Path("docs/cycle-arc-inputs.md")
PREV = "abd2fc02f27ac3adc6877626e7b345d0b41d2a2a62be8099510c539476b0a8a2"
METHODS = ("generated", "donor", "receiver", "both", "ratio", "ratio_ref", "pool")
ALL = (1 << len(METHODS)) - 1


def aligned(a, b, u, v):
    seen = {}
    used = set()
    stack = [(u, v)]
    while stack:
        x, y = stack.pop()
        if x in seen:
            if seen[x] != y:
                return None
            continue
        nx, mx, cx, px = a[x]
        ny, my, cy, py = b[y]
        if y in used or cx != cy:
            return None
        seen[x] = y
        used.add(y)
        stack.append((nx, ny))
        if mx is not None:
            if px[0] != py[0] or px[0] != "seam_equal" and px[1] != py[1]:
                return None
            stack.append((mx, my))
    return seen if len(seen) == len(used) == len(a) == len(b) else None


def maps(pred, goal):
    # Successor and mate are deterministic once we fix the root image.
    for i, a in enumerate(pred):
        u = min(a)
        for j, b in enumerate(goal):
            if len(a) != len(b):
                continue
            for v in b:
                lookup = aligned(a, b, u, v)
                if lookup is not None:
                    yield (
                        i,
                        j,
                        [
                            (x, y)
                            for x, y in lookup.items()
                            if a[x][1] is not None
                            and a[x][3][0] != "seam_equal"
                            and a[x][3][1]
                        ],
                    )


def bounds(n, entries):
    # Each arc between components stores all possible rooted alignments.
    live = np.zeros((n, n), bool)
    some = np.zeros((n, n), int)
    every = np.full((n, n), ALL, int)
    for i, j, mask in entries:
        live[i, j] = True
        some[i, j] |= mask
        every[i, j] &= mask
    penalty = (~live).astype(int) * (n + 1)
    if penalty[linear_sum_assignment(penalty)].any():
        raise ValueError("No role-preserving assignment")
    best = []
    worst = []
    for k in range(len(METHODS)):
        fail = (some & (1 << k)) == 0
        success = (every & (1 << k)) != 0
        best.append(int(not fail[linear_sum_assignment(penalty + fail)].any()))
        worst.append(int(success[linear_sum_assignment(penalty + success)].all()))
    return {"any": best, "all": worst}


def ratio(pool, d, r, fallback):
    if r == 0:
        return fallback
    return float(nearest(pool.values, d / r))


def predictions(kind, pool, d, r, x, y, target):
    base = pool.choose(d, r)[1]
    both = pool.choose(x, y)[1]
    return [
        base,
        pool.choose(x, r)[1],
        pool.choose(d, y)[1],
        both,
        ratio(pool, d, r, base) if kind == "gather" else base,
        ratio(pool, x, y, both) if kind == "gather" else both,
        float(nearest(pool.values, target)),
    ]


def prepare(g, seq, p, bank):
    src = structure(g)
    pred = rings(annotated(src, ops=seq), True)
    arcs = {}
    for (a, b, _), spec, op in zip(src[1], addresses(g), seq, strict=True):
        if op == 0:
            continue
        kind, side, menu = op
        key = key_for(bank, spec, kind, side)
        if key not in bank.cache:
            bank.cache[key] = Pool(bank.groups[key], kind)
        u, v = (a, b) if not side else (b, a)
        arcs[u] = (
            kind,
            bank.cache[key],
            p.edge(u).length(),
            p.edge(v).length(),
            menu[0],
        )
    return pred, arcs


def intervene(g, seq, p, bank, gt, truth, old):
    pred, arcs = prepare(g, seq, p, bank)
    goal = rings(truth, True)
    if len(pred) != len(goal):
        raise ValueError("Component count changed")
    cache = {}
    entries = []
    for i, j, links in maps(pred, goal):
        mask = ALL
        for u, v in links:
            if (u, v) not in cache:
                kind, pool, d, r, val = arcs[u]
                mate, _, q = truth[1][v]
                x, y = gt.edge(v).length(), gt.edge(mate).length()
                if q[3] != y or not q[1] or kind != q[0]:
                    raise ValueError("Role drift")
                values = predictions(kind, pool, d, r, x, y, q[2])
                if val != values[0]:
                    raise ValueError("Contour drift")
                hits = [quality((kind, True, t, None), q) == 4 for t in values]
                if any(hits) and not hits[-1]:
                    raise ValueError("Broken coverage")
                cache[u, v] = sum(int(h) << k for k, h in enumerate(hits))
            mask &= cache[u, v]
        entries.append((i, j, mask))
    z = bounds(len(pred), entries)
    if z["any"][0] != (old >= 7) or z["any"][-1] != (old >= 5):
        raise ValueError("Different previous grade")
    return z


def tables(rows):
    totals = []
    effects = []
    rng = np.random.default_rng(1212)
    if len(rows) != 500:
        raise ValueError("Different cohort")
    w = rng.multinomial(500, np.full(500, 0.002), size=10000).astype(float)
    for s, n in [
        ("overall", 500),
        ("nonmodal", 303),
        ("other", 197),
        ("shape", 36),
        ("procedure", 13),
    ]:
        g = [
            r
            for r in rows
            if s == "overall"
            or s == "nonmodal"
            and r["nonmodal"]
            or s == "other"
            and not r["nonmodal"]
            or s == r["group"]
        ]
        if len(g) != n:
            raise ValueError("Different subset")
        for m in READERS:
            if s in READERS and s != m:
                continue
            for bound in ("any", "all"):
                a = np.array([r[m][bound] if r[m] else [0] * len(METHODS) for r in g])
                base = np.array([r[m]["any"][0] if r[m] else 0 for r in g])
                diff = a - base[:, None]
                meta = {
                    "subset": s,
                    "reader": m,
                    "bound": bound,
                    "n": n,
                    "roles": sum(r[m] is not None for r in g),
                }
                if s == "overall":
                    lo, hi = np.percentile(w @ diff, [2.5, 97.5], axis=0)
                for k, name in enumerate(METHODS):
                    d = diff[:, k]
                    totals.append(
                        {
                            **meta,
                            "method": name,
                            "passed": int(a[:, k].sum()),
                            "gain": int(sum(d > 0)),
                            "loss": int(sum(d < 0)),
                        }
                    )
                    if s == "overall":
                        effects.append(
                            {
                                **meta,
                                "method": name,
                                "delta": int(d.sum()),
                                "lo": round(float(lo[k]), 3),
                                "hi": round(float(hi[k]), 3),
                            }
                        )
    return {"arc_inputs.csv": totals, "arc_effects.csv": effects}


def run(val, adr, refs, amounts, root, first, published):
    hashes, _, _, _, texts, truth = load_sources(val, adr, refs)
    src = root / "cycle_options"
    prev = root / "option_scores"
    out = root / "arc_inputs"
    m, pf = inputs(src, "all", "predict_cycle_options")
    history, of = inputs(prev, "all", "grade_cycle_options")
    if (
        digest(src / "all/done.json") != PRED
        or digest(prev / "all/done.json") != PREV
        or digest(PLAN) != m["plan"]
        or digest(refs) != history["refs"]
        or digest(amounts / "fit/all/done.json") != FIT
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "pred": PRED,
        "prev": PREV,
        "refs": digest(refs),
        "bank": FIT,
        "drawings": hashes,
        "helpers": {
            **history["helpers"],
            **signature(
                ("predict_cycle_options", "grade_cycle_options", "fit_contour_amounts")
            ),
        },
    }

    def sig(name):
        return [pf[name], of[name]]

    if published:
        record, index = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, index, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive mismatch")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced arc substitutions")
        return

    bank = load_fit(amounts)

    def one(i, name):
        p = checked(src, pf, i)
        old = checked(prev, of, i)
        if old["input"][0] != pf[name] or p["design"] != truth[i - 1]["design_id"]:
            raise ValueError("Mismatched input")
        result = {k: None for k in READERS}
        if max(old[k] for k in READERS) >= 3:
            text = texts["geometry"][i - 1]
            g = json.loads(text)
            pattern = parse_output(text, "geometry")[0]
            gt, graph = reference(truth[i - 1])
            labels = annotated(
                structure(json.loads(truth[i - 1]["geometry_text"])),
                truth=expected(gt, graph),
            )
            for m in READERS:
                if old[m] >= 3:
                    result[m] = intervene(
                        g, p["options"][m], pattern, bank, gt, labels, old[m]
                    )
        return {
            "input": sig(name),
            "nonmodal": old["nonmodal"],
            "group": old["group"],
            **result,
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "amounts", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
