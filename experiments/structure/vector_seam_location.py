"""Measure seam localization under a declaration-blind signed correspondence."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from predict_stitch_program import digest, read, record_json

from experiments.structure import audit_vector_intervals as old
from experiments.structure import signed_panel_cost as exact

metrics = old.metrics
graph = exact.graph
bench = exact.bench
rule = exact.rule
SPEC = Path("docs/vector-seam-location.md")
STUDY = "vector_seam_location"
ARCHIVES = {
    **old.ARCHIVES,
    old.STUDY: "7017d698727638eca5d1333000f051380f5c8591ca08874c1febdb8897faad3c",
}
LIMITS = (5, 10, 20)
STAGES = ("stable", "correct", "length", "own", "cut", "t2", "local10")


def choose(a, b, outline, edge):
    left, right = exact.components(a), exact.components(b)
    if len(left) != len(right):
        raise ValueError("Component count mismatch")
    C = np.full((len(left), len(right)), np.inf)
    picks = {}
    for i, x in enumerate(left):
        for j, y in enumerate(right):
            for panels, m in exact.options(a, b, x, y):
                v = sum(outline(u, w) for u, w in panels.items())
                v += sum(edge(u, w) / len(a[0][u[0]]) for u, w in m.items())
                if v < C[i, j]:
                    C[i, j] = v
                    picks[i, j] = panels, m
    panels, mapping = {}, {}
    pairs = bench.assign(C)
    for k in pairs:
        p, m = picks[k]
        panels.update(p)
        mapping.update(m)
    if not graph.signed(a, b, panels, mapping):
        raise ValueError("Invalid signed assignment")
    return panels, mapping, bench.total(C, pairs)


def view(p):
    g = {z.name: z for z in metrics._geoms(p, 2.0, "centroid")}
    edges = {
        (k, i): z
        for k, v in p.panels.items()
        for i, z in enumerate(metrics._edge_samples(v, g[k].centroid))
    }
    if any(e.shape != (16, 2) or not np.isfinite(e).all() for e in edges.values()):
        raise ValueError("Edge sampling")
    return g, edges


def assign(a, b, x, y):
    def outline(u, v):
        return metrics.chamfer_2d(x[0][u].samples, y[0][v].samples)

    def edge(u, v):
        return metrics.chamfer_2d(x[1][u], y[1][v])

    return choose(a, b, outline, edge)


def peak(mapping, x, y):
    return float(
        max(
            np.linalg.norm(
                x[1][tuple(u)][[0, -1]] - y[1][tuple(v)][[0, -1]], axis=1
            ).max()
            for u, v in mapping
        )
    )


def common(a, b, labels, ops, q):
    commands = {rule.pair(*v[1:3]): v for v in ops}

    def check(m):
        correct = True
        length = True
        for u, w in m.items():
            v = a[2][u][0]
            if u > v:
                continue
            kind, donor, t, r = labels[rule.pair(w, m[v])]
            x, y = (u, v) if w == donor else (v, u)
            op = commands[rule.pair(u, v)]
            correct &= bool(rule.agreement(kind, t, r, op, x).get("three"))
            length &= bool(old.residual(q, [kind, x, y, t]) <= 3)
        return correct, length

    costs = {(x, y): 0.0 for x in a[0] for y in b[0]}
    best = exact.solve(a, b, costs, check)
    out = {}
    for k, z in best.items():
        if z is not None:
            correct, length = check(z[2])
            if (k in ("rules", "both") and not correct) or (
                k in ("length", "both") and not length
            ):
                raise ValueError("Invalid witness")
        out[k] = int(z is not None)
    return out


def evaluate(p, q, gt, truth, ops, labels, panels, m):
    def edges(x, y, align="centroid", max_cost_mm=None):
        if panels[x.name] != y.name or align != "centroid" or max_cost_mm is not None:
            raise ValueError("Unexpected assignment")
        return {u[1]: v[1] for u, v in m.items() if u[0] == x.name}

    with patch.object(metrics, "match_edges", edges):
        g, info = old.intent_transfer(
            p, gt, truth, matching={"pairs": [(x, y, 0.0) for x, y in panels.items()]}
        )
    links = info["per_stitch"]
    refs = old.matched_ops(g)
    stitches = [(s.a, s.b, s.flip) for s in p.stitches]
    if not len(links) == len(stitches) == len(refs) == len(ops) == len(labels):
        raise ValueError("Incomplete mapping")
    if any(
        [m[tuple(u)] for u in s[:2]] != [tuple(u) for u in v["gt"]]
        for s, v in zip(stitches, links, strict=True)
    ):
        raise ValueError("Reference drift")
    acc = rule.score(labels, stitches, ops, links)["all"]
    report, _, seen = old.inspect(q, g)
    return {
        "correct": int(acc["full_rule"]),
        "role": int(acc["full_side"]),
        "length": int(all(old.residual(q, v) <= 3 for v in refs)),
        "own": int(all(old.residual(q, v) <= 3 for v in ops)),
        "cut": int(report["summary"]["T1"]["status"] != "fail"),
        "t2": int(len(seen) == len(stitches) and old.t2_from_report(report)),
        "links": links,
    }


def case(raw, codes, attachment, prior, rec, ref):
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = old.parse_output(old.compact(obj), "geometry")[0]
    gt, truth = old.reference(ref)
    a, b = graph.system(p), graph.system(gt)
    oriented = int(graph.signature(a) == graph.signature(b))
    if (
        oriented != prior["levels"]["oriented"]
        or rec["scores"]["original"]["joint"]
        != attachment["scores"]["interval"]["joint"]
    ):
        raise ValueError("Original outcome drift")
    controls = rec["scores"]
    row = {
        "unseen": rec["unseen"],
        "novel": rec["novel"],
        "oriented": oriented,
        "remaining": int(oriented and not controls["runs"]["signed"]),
        **{k: controls[k]["signed_joint"] for k in ("original", "runs")},
    }
    if not oriented:
        if row["original"] or row["runs"]:
            raise ValueError("Impossible success")
        return row
    ops = old.expand(obj, codes["policies"]["interval"])
    q = old.restore(p, **entry["solution"]["step"])
    if graph.system(q) != a:
        raise ValueError("Topology changed")
    x, y, z = map(view, (p, q, gt))
    panels, m, d = assign(a, b, x, z)
    later, n, e = assign(a, b, y, z)
    before = peak(m.items(), x, z)
    after = peak(n.items(), y, z)
    stable = int(m == n)
    labels = rule.expected(gt, truth)
    flags = evaluate(p, q, gt, truth, ops, labels, panels, m)
    upper = common(a, b, labels, ops, q)
    if (
        max(row["original"], row["runs"], flags["correct"] * flags["length"])
        > upper["both"]
    ):
        raise ValueError("Missing common witness")
    joint = (
        stable
        * flags["correct"]
        * flags["length"]
        * flags["cut"]
        * flags["t2"]
        * flags["own"]
    )
    row.update(
        flags,
        stable=stable,
        before=before,
        after=after,
        joint=joint,
        entry=sorted(m.items()),
        exit=sorted(n.items()),
        panels=panels,
        post_panels=later,
        price=[d, e],
        upper=upper,
    )
    for k in LIMITS:
        row[f"local{k}"] = int(max(before, after) <= k)
    for key in ("original", "runs"):
        if row[key]:
            row[key + "_peak"] = max(
                peak(rec["before"][key]["mapping"], x, z),
                peak(rec["after"][key]["mapping"], y, z),
            )
    return row


def first(row):
    return next((k for k in STAGES if not row[k]), "pass")


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    counts = []
    pairs = []
    stages = []
    for key, n in (("all", 500), ("unseen", 111), ("novel", 42), ("remaining", 100)):
        group = [v for v in rows if key == "all" or v[key]]
        if len(group) != n:
            raise ValueError("Different subgroup")
        cases = [r for r in group if r["oriented"]]
        summary = {
            "group": key,
            "n": n,
            "oriented": len(cases),
            **{
                k: sum(v["upper"][k] for v in cases)
                for k in ("rules", "length", "both")
            },
            **{
                "chosen_" + k: sum(v[k] for v in cases)
                for k in ("stable", "role", "correct", "length", "joint")
            },
        }
        if key == "all" and (
            len(cases),
            sum(v["original"] for v in cases),
            sum(v["runs"] for v in cases),
        ) != (301, 87, 97):
            raise ValueError("Lost prior outcomes")
        counts.append(summary)
        for h in (None, *LIMITS):
            flags = [r["joint"] * int(h is None or r[f"local{h}"]) for r in cases]
            for method in ("original", "runs"):
                oldhits = [r[method] for r in cases]
                control = sum(
                    r[method] and (h is None or r[method + "_peak"] <= h) for r in cases
                )
                diff = [x - y for x, y in zip(flags, oldhits, strict=True)]
                pairs.append(
                    {
                        "group": key,
                        "n": n,
                        "mm": h or "all",
                        "control": method,
                        "prior": sum(oldhits),
                        "control_local": control,
                        "candidate": sum(flags),
                        "gain": diff.count(1),
                        "loss": diff.count(-1),
                    }
                )
        for k in (*STAGES, "pass"):
            stages.append(
                {"group": key, "stage": k, "n": sum(first(r) == k for r in cases)}
            )
    return {
        "vector_location_counts.csv": counts,
        "vector_location_pairs.csv": pairs,
        "vector_location_stages.csv": stages,
    }


def run(root, paired, refs, published):
    old.private(root)
    archives = [
        (root / d, old.old.src.orig.bind(root / d, h)) for d, h in ARCHIVES.items()
    ]
    if (
        digest(paired / "geometry.val.jsonl") != old.old.src.IMAGES
        or digest(refs) != read(root / old.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Different reference split")
    targets = old.cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "source": ARCHIVES,
        "refs": digest(refs),
        "helpers": [
            digest(Path(m.__file__)) for m in (old, exact, graph, rule, metrics, bench)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            payload = case(
                *[old.checked(d, ff, i) for d, ff in archives], targets[i - 1]
            )
            rows.append(
                {
                    "rank": i,
                    "input": [ff[f"case_{i:03d}.json"] for _, ff in archives],
                    **payload,
                }
            )
            if i % 50 == 0:
                print(i, flush=True)
        exact.prev.p.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
