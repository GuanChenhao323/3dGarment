"""Exact shared-amount intervals for a fixed ordered correspondence and discrete role vector."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_ordered_bundles import rooted
from audit_ordered_instructions import annotated, quality, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_regional_programs import ARMS, FIT
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_bundle_axis import addresses, code
from predict_stitch_program import digest, read
from repeat_typed_grade import ALL
from scipy.optimize import linear_sum_assignment
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

STAGES = ("structure", "kind", "side", "global", "separate", "shared", "median")


def inventory(m, weights):
    options = {}
    for h, entries in enumerate(m["bank"]):
        for j, (types, logs, _) in enumerate(entries):
            low, high = weights[f"{h}_{j}"][-5:-3] if any(types) else (logs, logs)
            changing = set()
            bounds = []
            for t, a, b, c in zip(types, low, logs, high, strict=True):
                if not a <= b <= c or (t in (0, 3, 4) and c > a):
                    raise ValueError("Unexpected training range")
                if c > a:
                    changing.add((float(a), float(b), float(c)))
                bounds.append((t, code(t, b), math.exp(a), math.exp(c)))
            if len(changing) > 1:
                raise ValueError("Different ranges on shared entries")
            options[h, j] = bounds
    return options


def interval(q):
    kind, _, value, length = q
    if kind not in ("ease", "gather") or length <= 0:
        raise ValueError("Invalid directed command")
    center = value + int(kind == "ease")
    radius = 3 * center / length
    return center - radius, center + radius


def level(entries):
    # Compare in ratio units: ratio for a gather and 1 + cap for ease.
    result = 7
    common_lo, common_hi = -math.inf, math.inf
    for (t, op, lo, hi), q in entries:
        p = (
            ("seam_equal", False, None, None)
            if op == 0
            else (op[0], op[1] == 0, op[2], None)
        )
        z = quality(p, q)
        if z < 3:
            result = min(result, z)
            continue
        if not t:
            continue
        a, b = interval(q)
        lower, upper = (1.0, 1.5) if t < 3 else (1.1, 1.1 if t < 5 else 3.0)
        if max(a, lower) > min(b, upper):
            result = min(result, 3)
        if z == 4 and not lo - 1e-7 <= op[2] + int(op[0] == "ease") <= hi + 1e-7:
            raise ValueError("Median outside support")
        if lo == hi:
            if z < 4:
                result = min(result, 4)
            continue
        left, right = max(a, lo, lower), min(b, hi, upper)
        if left > right:
            result = min(result, 4)
        common_lo = max(common_lo, left)
        common_hi = min(common_hi, right)
        if z < 4:
            result = min(result, 6)
    if common_lo > common_hi:
        result = min(result, 5)
    return result


def compare_components(a, b, groups, options, m):
    if len(a) != len(b):
        return (0, 0)
    u = min(a, key=lambda x: sum(y[2] == a[x][2] for y in a.values()))
    best = [0, 0]
    local = {h: g for h, g in groups.items() if g[0][0] in a}
    for v in b:
        if b[v][2] != a[u][2]:
            continue
        mapping = rooted(a, b, u, v)
        if mapping is None:
            continue
        current = [7, 7]
        for h, items in local.items():
            selected = items[0][1]
            pool = [
                level([(options[h, j][t], b[mapping[x]][3]) for x, _, t in items])
                for j in range(len(m["bank"][h]))
            ]
            current[0] = min(current[0], pool[selected])
            current[1] = min(current[1], max(pool))
        best = [max(i, j) for i, j in zip(best, current, strict=True)]
    return best


def solve(v, reader, target, options, m):
    selected = {**v, "operations": v[reader]}
    data = shape(v["actions"])
    src = rings(annotated(data, ops=v[reader]), True)
    slots = addresses(selected, m)
    groups = defaultdict(list)
    for (x, _, _), (h, j, t) in zip(data[1], slots, strict=True):
        groups[h].append((x, j, t))
    if len(src) != len(target):
        raise ValueError("Different connected components")
    scores = np.array(
        [[compare_components(a, b, groups, options, m) for b in target] for a in src]
    )
    out = []
    for matrix in scores.transpose(2, 0, 1):
        for k in range(7, 0, -1):
            cost = (matrix < k).astype(int)
            if not cost[linear_sum_assignment(cost)].any():
                out.append(k)
                break
        else:
            raise ValueError("Lost sewn structure")
    return out


def evaluate(ref, base, rep, draw, prev, m, options):
    target = rings(
        annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        ),
        True,
    )
    plans = {
        k + "_" + s: (base["plans"] if s == ALL[0] else rep["plans"][s])[k]
        for s in ALL
        for k in ARMS
    }
    plans.update({"regional_" + k: draw["plans"][k] for k in ARMS})
    result = {}
    for name, v in plans.items():
        before = prev["results"][name][:2]
        z = (
            solve(v, "mode" if "marginal" in name else "operations", target, options, m)
            if before[0]
            else [0, 0]
        )
        if z[0] > z[1] or [4 if h == 7 else min(h, 3) for h in z] != before:
            raise ValueError("Changed nominal or median results")
        result[name] = z
    return result


def tables(rows, first):
    table = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed support")
        if not g:
            continue
        keys = list(g[0]["results"])
        pools = {k: [k] for k in keys}
        pools.update(previous=keys[:9], regional=keys[9:], union=keys)
        for name, items in pools.items():
            best = np.array(
                [[max(r["results"][k][j] for k in items) for j in range(2)] for r in g]
            )
            data = {
                t + "_" + s: int(sum(best[:, j] >= h))
                for j, t in enumerate(("emitted", "bundle"))
                for h, s in enumerate(STAGES, 1)
            }
            table.append(dict(support=tag, method=name, n=len(g), **data))
    return {"orderedamount_scores.csv": table}


def run(root, paired, refs, data, first, published):
    private(root)
    orig = root / "ordered_instructions"
    prev = root / "ordered_bundles"
    source, prior = inputs(prev, "all", "audit_ordered_bundles")
    meta, idx = inputs(orig, "all", "audit_ordered_instructions")
    sources = {
        "typed_draw": "plan_typed_links",
        "typed_repeat_draw": "repeat_typed_draw",
        "regional_draw": "decode_regional_programs",
    }
    files = {k: inputs(root / k, "all", s)[1] for k, s in sources.items()}
    fit = root / "regional_fit/all/done.json"
    if not (
        all(digest(root / k / "all/done.json") == meta["inputs"][k] for k in sources)
        and digest(refs) == meta["refs"]
        and digest(paired / "paired.json") == meta["paired"]
        and digest(fit) == FIT
        and meta["plan"] == digest(Path("docs/ordered-instructions.md"))
    ):
        raise ValueError("Drifted inputs")
    if source["origin"] != digest(orig / "all/done.json") or source["plan"] != digest(
        Path("docs/ordered-bundles.md")
    ):
        raise ValueError("Changed ordered inputs")
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "axis": digest(root / "axis_fit/full.json"),
        "helpers": signature(
            (
                "fit_bundle_axis",
                "predict_bundle_axis",
                "audit_ordered_bundles",
                "audit_ordered_instructions",
                "typed_capacity",
                "score_anonymous_beam",
                "score_rule_recovery",
                "read_bundle_roles",
                "score_coupled_images",
                "stitch_topology",
                "decode_regional_programs",
                "marginal_draw",
            )
        ),
        "plan": digest(Path("docs/ordered-amounts.md")),
        "origin": digest(prev / "all/done.json"),
        "fit": FIT,
    }
    m = read(fit)
    options = inventory(m, load_fit(root, data, {"paired": meta["paired"]}))
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        base, rep, draw = [checked(root / k, files[k], i) for k in sources]
        old = checked(orig, idx, i)
        if [old["input"][j] for j in (0, 1, 3)] != [files[k][name] for k in sources]:
            raise ValueError("Different designs")
        before = checked(prev, prior, i)
        if before["input"] != idx[name]:
            raise ValueError("Wrong case")
        rows.append(
            {
                "rank": i,
                "input": prior[name],
                "unseen": old["unseen"],
                "novel": old["novel"],
                "results": evaluate(truth[i - 1], base, rep, draw, before, m, options),
            }
        )
        if i % 100 == 0:
            print(i, flush=True)
    out = root / "ordered_amounts"
    data = tables(rows, first)
    if not published:
        seal(out, record, rows, first, data)
    part = "first" if first else "all"
    check, saved = inputs(out, part, Path(__file__).stem)
    if check != record:
        raise ValueError("Changed audit")
    for r in rows:
        if checked(out, saved, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for k, table in data.items():
        path = out / part / k
        if (
            render(table) != path.read_bytes()
            or published
            and render(table) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different summary")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
