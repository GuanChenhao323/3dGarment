"""Move a connected sewn run as a unit and test how much local error it can remove."""

import argparse
import math
from pathlib import Path

import numpy as np
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json

from experiments.structure import vector_location_scale as scale
from sewable.core.geometry import Arc

src = scale.src
old = scale.old
graph = src.graph
exact = scale.exact
SOURCE = "5f56ffa58d37f3f7bb2c26c932e11d785d0ba11d8d85e5c9ce0815d9f3fe3271"
STUDY = "sewn_run_slide"
SPEC = Path("docs/sewn-run-slide.md")
MODES = ("slide", "translate")


def runs(cycle, sewn):
    if not sewn:
        return []
    if not sewn.issubset(cycle):
        raise ValueError("Missing sewn address")
    if len(sewn) == len(cycle):
        return [(cycle, None, None)]
    ans = []
    for i, k in enumerate(cycle):
        if k in sewn and cycle[i - 1] not in sewn:
            r = []
            while cycle[(i + len(r)) % len(cycle)] in sewn:
                r.append(cycle[(i + len(r)) % len(cycle)])
            ans.append((r, cycle[i - 1], cycle[(i + len(r)) % len(cycle)]))
    return ans


def offset(error, direction, mode):
    d = error.mean(axis=0)
    if mode == "slide":
        u = direction @ direction
        if u <= 1e-16:
            return np.zeros(2)
        d = direction * ((direction @ d) / u)
    elif mode != "translate":
        raise ValueError("Bad mode")
    return d * (10.0 / max(10.0, float(np.abs(d).sum())))


def move(panel, edges, delta):
    ids = {v for i in edges for v in panel.endpoints[i]}
    for j in ids:
        panel.vertices[j] += delta
    for j in edges:
        e = panel.edges[j]
        for i in range(1, len(e.pts) - 1):
            e.pts[i] = e.pts[i] + delta
    panel.sync_edges()


def limits(errors):
    # Relax the centroid displacement to an arbitrary panel offset.
    # The centered run translations have joint Euclidean norm <= 10 sqrt(N).
    n = sum(len(x) for x in errors)
    within = sum(np.sum((x - x.mean(0)) ** 2) for x in errors)
    means = np.concatenate(errors)
    spread = max(0.0, float(np.sum((means - means.mean(0)) ** 2) - within))
    return float(within), float(
        within + max(0.0, math.sqrt(spread) - 10 * math.sqrt(n)) ** 2
    )


def groups(p, m, x, target):
    floors = [0.0, 0.0]
    blocks = []
    for name, panel in p.panels.items():
        used = {i for k, i in m if k == name}
        local = []
        for run, a, b in runs(graph.cycle(panel), used):
            err = np.vstack(
                [target[m[name, i]][[0, -1]] - x[name, i][[0, -1]] for i in run]
            )
            local.append(err)
            if a is None or any(isinstance(panel.edges[k], Arc) for k in (a, b)):
                continue
            direction = panel.edges[run[-1]].end - panel.edges[run[0]].start
            blocks.append((name, run, err, direction))
        if local:
            u, v = limits(local)
            floors[0] += u
            floors[1] += v
    return blocks, floors


def sse(x, m, target):
    return float(np.sum((scale.points(x, m) - scale.points(target, m.values())) ** 2))


def edit(p, m, gt, truth, ops, row, blocks, mode, initial, target):
    q = p.copy()
    actions = []
    frozen = initial
    for name, run, err, direction in blocks:
        d = offset(err, direction, mode)
        if np.linalg.norm(d) < 1e-8:
            continue
        move(q.panels[name], run, d)
        actions.append([name, run, d.tolist()])
        frozen += float(np.sum((err - d) ** 2) - np.sum(err**2))
    if graph.system(p) != graph.system(q):
        raise ValueError("Changed addresses")
    for k, v in q.panels.items():
        if np.max(np.abs(p.panels[k].vertices - v.vertices).sum(axis=1)) > 10.000001:
            raise ValueError("Budget exceeded")
    for u in m:
        if abs(p.edge(u).length() - q.edge(u).length()) > 1e-6:
            raise ValueError("Sewn length changed")
    flags = src.evaluate(
        p, q, gt, truth, ops, old.expected(gt, truth), row["panels"], m
    )
    if (
        not all(flags[k] for k in ("correct", "own", "length", "t2"))
        or flags["links"] != row["links"]
    ):
        raise ValueError("Lost command or target")
    reject = int(not flags["cut"])
    if reject != int(bool(failures(q))):
        raise ValueError("Cut disagreement")
    final = initial if reject else sse(scale.shapes(q), m, target)
    return {
        "moves": actions,
        "reject": reject,
        "final": final,
        "fixed_center": initial if reject else frozen,
    }


def case(raw, codes, row, prior, ref):
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = old.restore(
        old.parse_output(old.compact(obj), "geometry")[0], **entry["solution"]["step"]
    )
    gt, truth = old.reference(ref)
    ops = old.expand(obj, codes["policies"]["interval"])
    m = {tuple(k): tuple(v) for k, v in row["exit"]}
    if failures(p) or not graph.signed(
        graph.system(p), graph.system(gt), row["panels"], m
    ):
        raise ValueError("Invalid parent")
    x, target = map(scale.shapes, (p, gt))
    initial = sse(x, m, target)
    n = 2 * len(m)
    if abs(math.sqrt(initial / n) - prior["result"]["final"]["rms"]) > 1e-7:
        raise ValueError("Wrong parent RMS")
    blocks, floors = groups(p, m, x, target)
    ans = {"initial": initial, "n": n, "eligible": len(blocks), "floor": floors}
    for mode in MODES:
        r = ans[mode] = edit(p, m, gt, truth, ops, row, blocks, mode, initial, target)
        if floors[1] > r["final"] + 1e-5:
            raise ValueError("Bound contradicted")
    return ans


def tables(rows):
    report = []
    bound = []
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong denominator")
    for g, n in (("all", 109), ("original", 87), ("merged_only", 10), ("extra", 12)):
        seq = [
            x["result"] for x in rows if x["result"] and (g == "all" or x["groups"][g])
        ]
        if len(seq) != n:
            raise ValueError("Unexpected sample")
        initial = sum(x["initial"] for x in seq)
        bound.append(
            {
                "group": g,
                "n": n,
                "eligible": sum(bool(x["eligible"]) for x in seq),
                "runs": sum(x["eligible"] for x in seq),
                **{
                    k: round(1e6 * (1 - sum(x["floor"][j] for x in seq) / initial))
                    for j, k in enumerate(("free_upper_ppm", "budget_upper_ppm"))
                },
            }
        )
        for mode in MODES:
            gain = [
                math.sqrt(x["initial"] / x["n"]) - math.sqrt(x[mode]["final"] / x["n"])
                for x in seq
            ]
            removed = 1 - sum(x[mode]["final"] for x in seq) / initial
            report.append(
                {
                    "group": g,
                    "mode": mode,
                    "n": n,
                    "active": sum(bool(x[mode]["moves"]) for x in seq),
                    "reject": sum(x[mode]["reject"] for x in seq),
                    "accepted": sum(
                        bool(x[mode]["moves"]) and not x[mode]["reject"] for x in seq
                    ),
                    "gain": sum(v > 1e-7 for v in gain),
                    "loss": sum(v < -1e-7 for v in gain),
                    "better1": sum(v >= 1 for v in gain),
                    "worse1": sum(v <= -1 for v in gain),
                    "median_um": round(1000 * np.median(gain)),
                    "removed_ppm": round(removed * 1e6),
                    "fixed_center_ppm": round(
                        1e6 * (1 - sum(x[mode]["fixed_center"] for x in seq) / initial)
                    ),
                    "pass_share": int(sum(v >= 1 for v in gain) * 2 >= n),
                    "pass_pooled": int(removed >= 0.1),
                }
            )
    gate = [
        {
            "mode": k,
            "advance": int(
                all(
                    (
                        v["pass_share"]
                        if v["group"] in ("original", "extra")
                        else v["pass_pooled"]
                        if v["group"] == "all"
                        else 1
                    )
                    for v in report
                    if v["mode"] == k
                )
            ),
        }
        for k in MODES
    ]
    return {
        "sewn_slide_scores.csv": report,
        "sewn_slide_limits.csv": bound,
        "sewn_slide_gate.csv": gate,
    }


def run(root, paired, refs, published):
    old.private(root)
    paths = {k: src.ARCHIVES[k] for k in ("draw", "joint_ease")}
    paths[src.STUDY] = scale.SOURCE
    paths[scale.STUDY] = SOURCE
    archives = [
        (root / k, old.old.src.orig.bind(root / k, h)) for k, h in paths.items()
    ]
    if (
        digest(paired / "geometry.val.jsonl") != old.old.src.IMAGES
        or digest(refs) != read(root / src.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Wrong split")
    targets = old.cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paths": paths,
        "refs": digest(refs),
        "helpers": [
            digest(Path(m.__file__)) for m in (src, graph, scale, old, scale.metrics)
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
            key = f"case_{i:03d}.json"
            row, prior = [old.checked(d, f, i) for d, f in archives[2:]]
            deps = [f[key] for _, f in archives]
            if deps[:3] != prior["input"]:
                raise ValueError("Unpaired")
            result = None
            if row.get("joint", 0):
                raw, codes = [old.checked(d, f, i) for d, f in archives[:2]]
                result = case(raw, codes, row, prior, targets[i - 1])
            rows.append(
                {"rank": i, "input": deps, "groups": prior["groups"], "result": result}
            )
            if i % 100 == 0:
                print(i, flush=True)
        exact.prev.p.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
