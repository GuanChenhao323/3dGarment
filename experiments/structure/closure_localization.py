"""Compare four sealed closure drawings under one signed endpoint assignment."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from ordered_maps import reduced
from scipy.optimize import linear_sum_assignment
from stitch_topology import contour_key
from summarize_visual_mates import interval

from experiments.structure import image_closure as base
from experiments.structure import intrinsic_seam_spacing as rigid

old = base.old
model = base.model
STUDY = "closure_localization"
SPEC = Path("docs/closure-localization.md")
ARCHIVES = {
    "image_closure/drawings": "fc18b342b683282c67224caef003c6d9eb7d8f14bd00969155cfa68232aa9ce5",
    "image_closure": "ce46a95a324873a31be7bf2f07dd4f5651b181d12824f47be21ee032527294b5",
}
ARMS = base.src.ARMS
TESTS = ("over", "excluded")
LIMITS = (10, 20, 40, 0)
EPS = 1e-7
INF = float("inf")


def best(cost):
    # Replace missing matches by a value above every finite assignment.
    finite = np.isfinite(cost)
    rows, cols = linear_sum_assignment(
        np.where(finite, cost, np.abs(cost[finite]).sum() * 2 + 1)
    )
    return float(cost[rows, cols].sum()), list(
        zip(rows.tolist(), cols.tolist(), strict=True)
    )


def support(block):
    values = np.array(
        [[min(v["free"][0] for v in cell) for cell in line] for line in block]
    )
    total, pairs = best(values)
    chosen = [min(block[i][j], key=lambda c: c["free"][0]) for i, j in pairs]
    allowed = []
    for i, line in enumerate(block):
        row = []
        for j, cell in enumerate(line):
            rest, _ = best(np.delete(np.delete(values, i, axis=0), j, axis=1))
            row.append([v for v in cell if v["free"][0] + rest <= total + EPS])
        allowed.append(row)
    return chosen, allowed


def optimize(blocks, k, test):
    # All costs are additive. Each block is independent.
    pos = TESTS.index(test) + 1
    score = {
        "fixed": 0.0,
        "optimistic": 0.0,
        "lower": 0.0,
        "upper": 0.0,
        "min_bad": 0.0,
        "fixed_bad": 0.0,
    }
    for block, choice, allowed in blocks:
        score["fixed"] += sum(v[k][0] for v in choice)
        score["fixed_bad"] += sum(v[k][pos] for v in choice)

        def costs(grid, mode, k=k, pos=pos):
            def cell_cost(cell):
                if mode == "bad":
                    return min(v[k][pos] for v in cell)
                if mode == "worst":
                    return -max((v[k][0] for v in cell), default=-INF)
                return min((v[k][0] for v in cell if not v[k][pos]), default=INF)

            return np.array([[cell_cost(cell) for cell in line] for line in grid])

        score["min_bad"] += best(costs(block, "bad"))[0]
        score["optimistic"] += best(costs(block, "good"))[0]
        score["lower"] += best(costs(allowed, "good"))[0]
        # Every surviving cell lies on a Free-optimal matching, within tolerance.
        # One failing local map suffices to rule out success on every tie.
        if any(v[k][pos] for line in allowed for cell in line for v in cell):
            score["upper"] = INF
        else:
            score["upper"] -= best(costs(allowed, "worst"))[0]
    if score["min_bad"] > score["fixed_bad"] or bool(score["min_bad"]) == math.isfinite(
        score["optimistic"]
    ):
        raise ValueError("Feasibility inconsistency")
    fixed = INF if score["fixed_bad"] else score["fixed"]
    if not (
        score["optimistic"] <= score["lower"] + EPS
        and score["lower"] <= fixed + EPS
        and fixed <= score["upper"] + EPS
    ):
        raise ValueError("Invalid envelope")
    return score


def stats(p, edges):
    return {
        u: (
            np.stack((p.edge(u).start, p.edge(u).end)),
            p.edge(u).length(),
            base.individual(p.edge(u), 10.0)[0],
        )
        for u in edges
    }


def local(m, graph, labels, cache, targets):
    groups = {}
    for u, v in m.items():
        groups.setdefault(u[0], []).append((u, v))
    row = {}
    for k, info in cache.items():
        cost = 0.0
        for pairs in groups.values():
            a = np.vstack([info[u][0] for u, v in pairs])
            b = np.vstack([targets[v] for u, v in pairs])
            cost += float(np.sum(rigid.fit(a, b)[2] ** 2))
        over = excluded = 0
        for a, b, _ in graph[1]:
            if a not in m:
                continue
            kind, donor, v, _ = labels[base.pair(m[a], m[b])]
            if m[b] == donor:
                a, b = b, a
            if m[a] != donor:
                raise ValueError("Wrong donor")
            _, x, rx = info[a]
            _, y, ry = info[b]
            over += int(base.seam_line_residual(kind, x, y, v) > 3.0)
            excluded += int(base.floor_error([kind, a, b, v], rx, ry) > 3.000001)
        row[k] = (cost, over, excluded)
    return row


def measure(drawings, target, truth, prior):
    graph = old.structure(drawings["free"]["geometry"])
    gt, decl = truth
    labels = base.expected(gt, decl)
    used = {e for a, b, _ in graph[1] for e in (a, b)}
    cache = {}
    for k in ARMS:
        d = drawings[k]
        if d["status"] != "ok" or old.structure(d["geometry"]) != graph:
            raise ValueError("Changed drawing")
        p = base.parse_output(base.compact(d["geometry"]), "geometry")[0]
        if int(bool(base.failures(p))) != prior["scores"][k]["cut"]:
            raise ValueError("Cut drift")
        cache[k] = stats(p, used)
    targets = {
        u: np.stack((gt.edge(u).start, gt.edge(u).end))
        for a, b, _ in target[1]
        for u in (a, b)
    }
    blocks = []
    addresses = []
    ties = False
    for b in base.alternatives(graph, target):
        table = []
        for line in b:
            cells = []
            for options in line:
                cell = []
                for m in options:
                    cell.append(
                        {
                            **local(m, graph, labels, cache, targets),
                            "mapping": sorted(m.items()),
                        }
                    )
                cells.append(cell)
            table.append(cells)
        chosen, allowed = support(table)
        blocks.append((table, chosen, allowed))
        ties |= sum(len(c) for r in allowed for c in r) > len(chosen)
        for pick in chosen:
            addresses.extend(pick["mapping"])
    n = 2 * len(used)
    if len(addresses) != len(used) or n != 4 * prior["n"]:
        raise ValueError("Incomplete endpoints")
    out = {}
    for k in ARMS:
        ctrl = prior["scores"][k]
        v = out[k] = {"cut": int(ctrl["cut"])}
        for test in TESTS:
            z = optimize(blocks, k, test)
            if z["min_bad"] != ctrl[test]:
                raise ValueError("Archived minima changed")
            v["rms"] = math.sqrt(z["fixed"] / n)
            v[test] = {
                "bad": int(z["fixed_bad"]),
                **{
                    name: (math.sqrt(z[name] / n) if math.isfinite(z[name]) else None)
                    for name in ("optimistic", "lower", "upper")
                },
            }
    return {"ties": int(ties), "addresses": addresses, "scores": out}


def credit(v, test, h, mode="fixed"):
    if v is None or v["cut"]:
        return 0
    if mode == "fixed":
        value = v["rms"] if not v[test]["bad"] else None
    else:
        value = v[test][mode]
    return int(value is not None and (not h or value <= h + 1e-8))


def effects(group, seq, test, h):
    changes = []
    xs = []
    for r in seq:

        def hit(k, mode="fixed", r=r):
            return credit(r["scores"].get(k), test, h, mode)

        xs.append([hit("predicted") - hit(k) for k in ARMS[1:]])
    obs = interval(np.array(xs, dtype=float))
    stats = cluster([r["key"] for r in seq], xs)
    for j, k in enumerate(ARMS[1:]):
        vals = [x[j] for x in xs]
        mean, lo, hi = obs[j]
        st = stats[j]
        if mean != st["delta_ppm"]:
            raise ValueError("Paired contrast changed")
        changes.append(
            {
                "group": group,
                "test": test,
                "mm": h or "all",
                "control": k,
                "gain": vals.count(1),
                "loss": vals.count(-1),
                "delta_ppm": int(mean),
                "lo": int(lo),
                "hi": int(hi),
                "orders": st["groups"],
                "cluster_lo": st["lo_ppm"],
                "cluster_hi": st["hi_ppm"],
            }
        )
    return changes


def tables(rows):
    if [v["rank"] for v in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    totals = []
    contrasts = []
    for group, n, count in (("all", 500, 301), ("unseen", 111, 29), ("novel", 42, 4)):
        seq = [r for r in rows if group == "all" or r[group]]
        valid = [v for v in seq if v["scores"]]
        if len(seq) != n or len(valid) != count:
            raise ValueError("Wrong membership")
        for test in TESTS:
            for h in LIMITS:
                contrasts.extend(effects(group, seq, test, h))
                for k in ARMS:
                    scores = [r["scores"][k] for r in valid]
                    c = {
                        mode: sum(credit(v, test, h, mode) for v in scores)
                        for mode in ("fixed", "optimistic", "lower", "upper")
                    }
                    if not c["upper"] <= c["fixed"] <= c["lower"] <= c["optimistic"]:
                        raise ValueError("Bad tie range")
                    totals.append(
                        {
                            "group": group,
                            "n": n,
                            "eligible": count,
                            "ties": sum(v["ties"] for v in valid),
                            "test": test,
                            "mm": h or "all",
                            "arm": k,
                            "cut_ok": sum(not v["cut"] for v in scores),
                            "located": sum(
                                not h or v["rms"] <= h + 1e-8 for v in scores
                            ),
                            "length_ok": sum(v[test]["bad"] == 0 for v in scores),
                            "joint_screen": c["fixed"],
                            "tie_min": c["upper"],
                            "tie_max": c["lower"],
                            "best_map": c["optimistic"],
                        }
                    )
    return {
        "localized_closure_counts.csv": totals,
        "localized_closure_pairs.csv": contrasts,
        "localized_closure_gate.csv": [decision(totals)],
    }


def decision(totals):
    items = {
        (r["arm"], r["mm"]): r
        for r in totals
        if r["group"] == "all" and r["test"] == "over"
    }

    def delta(control, h, p, q):
        return items["predicted", h][p] - items[control, h][q]

    def passes(p, q, a, b):
        d = delta("equal", 20, p, q)
        return int(
            d > 0
            and delta("shift", 20, p, q) > 0
            and 2 * d >= delta("equal", "all", a, b)
        )

    fixed = passes(*(["joint_screen"] * 4))
    robust = passes("tie_min", "tie_max", "tie_max", "tie_min")
    possible = passes("tie_max", "tie_min", "tie_min", "tie_max")
    return {"fixed": fixed, "robust": robust, "possible": possible, "advance": robust}


def run(root, paired, refs, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    truth = old.cohort(paired, refs)
    if old.digest(refs) != old.read(root / base.STUDY / "protocol.json")["refs"]:
        raise ValueError("Changed targets")
    out = root / STUDY
    stamp = {
        "archives": ARCHIVES,
        "code": old.digest(Path(__file__)),
        "plan": old.digest(SPEC),
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "modules": [old.digest(Path(m.__file__)) for m in (base, rigid, model)],
        "helpers": model.signature(
            (
                "minimum_seam_radius",
                "seam_reach",
                "ordered_maps",
                "cluster_plan_rules",
                "summarize_visual_mates",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            d, r = [old.checked(p, idx, i) for p, idx in arc]
            deps = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            if r["input"] != deps[0]:
                raise ValueError("Unpaired inputs")
            ref = truth[i - 1]
            target = old.structure(json.loads(ref["geometry_text"]))
            signature = contour_key(*reduced(target)[0])
            if (
                int(
                    old.compare(
                        old.structure(d["drawings"]["free"]["geometry"]), target
                    )["oriented"]
                )
                != r["eligible"]
            ):
                raise ValueError("Wrong signed group")
            result = (
                measure(d["drawings"], target, base.reference(ref), r)
                if r["eligible"]
                else {"scores": {}}
            )
            rows.append(
                {
                    "rank": i,
                    "input": deps,
                    "key": signature,
                    "unseen": r["unseen"],
                    "novel": r["novel"],
                    **result,
                }
            )
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
