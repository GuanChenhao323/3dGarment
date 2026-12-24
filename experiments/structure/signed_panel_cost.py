"""Exact assignment costs under topology, instruction and residual restrictions."""

import argparse
from pathlib import Path

import match_witness as bench
import numpy as np
from predict_stitch_program import digest, read, record_json

from experiments.structure import equal_count_mapping as prev
from experiments.structure import partial_residuals as evaluator
from experiments.structure import sewn_mapping as graph
from sewable.eval import metrics

rule = evaluator.rule
base = prev.base
SPEC = Path("docs/signed-panel-cost.md")
STUDY = "signed_panel_cost"
MODES = ("order", "rules", "length", "both")
ARCHIVES = {
    prev.STUDY: "c34385a6c1b4cc4aa0e294ce60925bc5cfe2e29d603d60989c49b40c3d4489ed",
    **prev.ARCHIVES,
}
ARMS = prev.prev.ARMS


def packed(s):
    keys, _, mate = s
    idx = {u: (name, i) for name, nodes in keys.items() for i, u in enumerate(nodes)}
    return {k: max(1, len(v)) for k, v in keys.items()}, [
        (idx[u], idx[v], f) for u, (v, f) in mate.items() if u < v
    ]


def components(s):
    keys, _, mate = s
    seen = set()
    out = []
    for root in sorted(keys):
        if root in seen:
            continue
        pending = [root]
        seen.add(root)
        for k in pending:
            for u in keys[k]:
                j = mate[u][0][0]
                if j not in seen:
                    pending.append(j)
                    seen.add(j)
        out.append(sorted(pending))
    return out


def options(a, b, left, right):
    if sorted(len(a[0][k]) for k in left) != sorted(len(b[0][k]) for k in right):
        return
    ports = [x for k in left for x in a[0][k]]
    if not ports:
        yield {left[0]: right[0]}, {}
        return
    u = ports[0]
    for v in (x for k in right for x in b[0][k]):
        mapping = {}
        taken = set()
        todo = [(u, v)]
        while todo:
            x, y = todo.pop()
            if x in mapping:
                if mapping[x] != y:
                    break
                continue
            if y in taken or a[2][x][1] != b[2][y][1]:
                break
            mapping[x] = y
            taken.add(y)
            todo.extend(((a[1][x], b[1][y]), (a[2][x][0], b[2][y][0])))
        else:
            panels = {x[0]: y[0] for x, y in mapping.items()}
            if (
                len(mapping) != len(ports)
                or set(panels) != set(left)
                or set(panels.values()) != set(right)
                or any(panels[x[0]] != y[0] for x, y in mapping.items())
            ):
                raise ValueError("Component drift")
            yield panels, mapping


def solve(a, b, cost, test):
    left, right = components(a), components(b)
    if len(left) != len(right):
        raise ValueError("Different component counts")
    n = len(left)
    values = {k: np.full((n, n), np.inf) for k in MODES}
    best = {}
    for i, x in enumerate(left):
        for j, y in enumerate(right):
            for panels, mapping in options(a, b, x, y):
                price = sum(cost[u, v] for u, v in panels.items())
                rules, length = test(mapping)
                for k, ok in zip(
                    MODES, (True, rules, length, rules and length), strict=True
                ):
                    if ok and price < values[k][i, j]:
                        values[k][i, j] = price
                        best[k, i, j] = panels, mapping
    out = {}
    for k, c in values.items():
        try:
            pairs = bench.assign(c)
        except ValueError as exc:
            if "infeasible" not in str(exc):
                raise
            out[k] = None
            continue
        panels = {}
        mapping = {}
        for i, j in pairs:
            p, m = best[k, i, j]
            panels.update(p)
            mapping.update(m)
        if not graph.signed(a, b, panels, mapping):
            raise ValueError("Invalid combined map")
        out[k] = (bench.total(c, pairs), panels, mapping)
    return out


def evaluate(raw, final, ops, target):
    gt, decl = target
    labels = rule.expected(gt, decl)
    a, b = graph.system(raw), graph.system(gt)
    commands = {rule.pair(*op[1:3]): op for op in ops}
    if len(commands) != len(raw.stitches) or not len(commands) == len(ops) == len(
        labels
    ):
        raise ValueError("Wrong count")
    left, right = [metrics._geoms(z, 2.0, "centroid") for z in (raw, gt)]
    pn, gn = [[x.name for x in seq] for seq in (left, right)]
    matrix = np.array(
        [[metrics.chamfer_2d(x.samples, y.samples) for y in right] for x in left]
    )
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite panel")
    price = {(x, y): matrix[i, j] for i, x in enumerate(pn) for j, y in enumerate(gn)}
    cost = bench.total(matrix, bench.assign(matrix))
    check = bench.minimum(bench.blocks(packed(a), packed(b)), pn, gn, matrix)[0]

    def test(mapping):
        good = fit = True
        for u, w in mapping.items():
            v = a[2][u][0]
            if u > v:
                continue
            kind, donor, r, length = labels[rule.pair(w, mapping[v])]
            x, y = (u, v) if w == donor else (v, u)
            op = commands[rule.pair(u, v)]
            good &= bool(rule.agreement(kind, r, length, op, x).get("three", 0))
            fit &= base.residual(final, [kind, x, y, r]) <= 3
        return good, fit

    result = solve(a, b, price, test)
    if not result["order"] or abs(check - result["order"][0]) > bench.EPS:
        raise ValueError("Independent cost mismatch")
    witnesses = {}
    stitches = [(s.a, s.b, s.flip) for s in raw.stitches]
    for k, solution in result.items():
        if solution is None:
            witnesses[k] = None
            continue
        amount, panels, mapping = solution
        if amount < check - bench.EPS or amount < cost - bench.EPS:
            raise ValueError("Invalid bound")
        links = []
        for i, (x, y, _) in enumerate(stitches):
            pair = [mapping[tuple(x)], mapping[tuple(y)]]
            links.append(
                {
                    "stitch": i,
                    "source": "gt_match",
                    "gt": pair,
                    "type": labels[rule.pair(*pair)][0],
                }
            )
        ok = rule.score(labels, stitches, ops, links)["all"]["full_rule"]
        refs = evaluator.recover(raw, gt, labels, links)
        passed = int(all(d <= 3 for d, _ in evaluator.evaluate(final, refs).values()))
        if (
            (ok, passed) != test(mapping)
            or (k in ("rules", "both") and not ok)
            or (k in ("length", "both") and not passed)
        ):
            raise ValueError("Invalid witness")
        witnesses[k] = {
            "excess": max(0.0, amount - cost),
            "panels": panels,
            "links": links,
            "ok": ok,
            "passed": passed,
        }
    return {"base": cost, "minima": witnesses}


def one(arm, text, item, ref, row, raw, guard, choice):
    if row["focus"] and row["reason"] != "order":
        group = "panel" if row["reason"] == "panel" else "edge"
    elif raw["results"]["original"]["complete"]:
        group = "complete"
    else:
        return None
    p = base.parse_output(text, arm)[0]
    z, ops = base.reconstruct(
        p, item["variants"], "emitted" if arm == "program" else "procedure"
    )
    if arm == "program":
        v = guard["methods"]["emitted"]
        pick = v["least"] if v["trigger"] else choice["methods"]["emitted"]
        z = prev.p.proj.restore(p, z, {tuple(i) for i in pick["keep"]})
    value = evaluate(p, z, ops, base.reference(ref))
    best = value["minima"]
    if group != "panel" and best["order"]["excess"] > bench.EPS:
        raise ValueError("Initial map should suffice")
    if (row["original"] or row["runs"]["joint"]) and best["both"] is None:
        raise ValueError("Joint without witness")
    return {"group": group, "joint": row["original"], **value}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Population mismatch")
    out = []
    gate = []
    for k, ns, hits in (
        ("program", (126, 40, 16), 64),
        ("geometry", (141, 34, 14), 63),
    ):
        seq = [r[k] for r in rows if r[k]]
        if sum(r["joint"] for r in seq) != hits:
            raise ValueError("Joint drift")
        for g, n in zip(("complete", "panel", "edge"), ns, strict=True):
            sub = [r["minima"] for r in seq if r["group"] == g]
            if len(sub) != n:
                raise ValueError("Changed support")
            for t in MODES:
                gaps = [x[t]["excess"] for x in sub if x[t] is not None]
                out.append(
                    {
                        "arm": k,
                        "support": g,
                        "mode": t,
                        "n": n,
                        "possible": len(gaps),
                        "tied": sum(x <= bench.EPS for x in gaps),
                        "within2": sum(x <= 2 + bench.EPS for x in gaps),
                        "median_um": round(1000 * float(np.median(gaps)))
                        if gaps
                        else "NA",
                        "max_um": round(1000 * max(gaps)) if gaps else "NA",
                    }
                )
            if g == "panel":
                gate.append(
                    {
                        "arm": k,
                        "n": n,
                        "near": int(2 * out[-1]["within2"] >= n),
                        "unreachable": n - out[-1]["possible"],
                        "rules": out[-3]["possible"],
                        "length": out[-2]["possible"],
                        "both_separate": sum(
                            bool(x["rules"] and x["length"]) for x in sub
                        ),
                        "joint_map": out[-1]["possible"],
                    }
                )
    return {"signed_costs.csv": out, "signed_limits.csv": gate}


def run(val, adr, refs, root, published):
    base.private(root)
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    paths = [(root / k, prev.p.src.bind(root / k, h)) for k, h in ARCHIVES.items()]
    stamp = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "sources": hashes,
        "reference": digest(refs),
        "helpers": [
            digest(Path(m.__file__))
            for m in (base, prev, bench, evaluator, graph, rule, metrics, prev.p.proj)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            sig = [f[key] for _, f in paths]
            r = base.archive(*paths[0], i)
            if r["input"] != sig[1:]:
                raise ValueError("Wrong input")
            result = {"rank": i, "input": sig}
            raw = base.archive(*paths[2], i)
            draw, _, sources = get(i)
            guard, choice = [base.archive(*paths[j], i) for j in (4, 5)]
            if (
                base.archive(*paths[3], i)["input"][2:]
                != [sources["grade8"], sources["draw8"]]
                or cases[i - 1]["design_id"] != truth[i - 1]["design_id"]
            ):
                raise ValueError("Different drawing")
            for k in ARMS:
                result[k] = one(
                    k,
                    texts[k][i - 1],
                    draw["drawings"][k],
                    truth[i - 1],
                    r[k],
                    raw[k],
                    guard,
                    choice,
                )
            rows.append(result)
            if i % 50 == 0:
                print(i, flush=True)
        prev.p.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
