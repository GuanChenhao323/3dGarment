"""Intersect simultaneous gather acceptability with independent length intervals."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import gather_menu_transfer as prev
from experiments.structure import projection_barriers as bounds
from experiments.structure import signed_panel_cost as search
from sewable.gen.stitch_program import compact

STUDY = "gather_motion_screen"
SPEC = Path("docs/gather-motion-screen.md")
ARCHIVES = {
    prev.STUDY: "ad0585cc0f469447388967063ed6586fa48c4b88b798d95bab1f2bbbb4c2e60a",
    **prev.ARCHIVES,
}
pred = prev.pred
store = prev.store
MODES = ("fixed", "free")


def intervals(p):
    edges = {tuple(u) for s in p.stitches for u in (s.a, s.b)}
    return {
        u: {
            "fixed": bounds.individual(p.edge(u), 10.0)[1],
            "free": bounds.relaxed(p.edge(u)),
        }
        for u in edges
    }


def floor(code, x, y, limits, mode):
    if not code:
        op = ["seam_equal", x, y, None]
    else:
        if code[1]:
            x, y = y, x
        op = [code[0], x, y, code[2]]
    return bounds.floor_error(op, limits[x][mode], limits[y][mode]) <= 3 + bounds.EPS


def combine(local):
    """All restrictions for a given bundle must hold on a common index."""
    masks = {}
    for group, mask in local:
        masks[group] = masks.get(group, prev.exchange.ALL) & mask
        if not masks[group]:
            return False
    return True


def inspect(links, truth, limits):
    accept = []
    feasible = {mode: [] for mode in MODES}
    flags = {
        f"{m}_{k}": 0
        for m in MODES
        for k in ("frozen", "reference", "candidate", "current")
    }
    for x, y, u, v, key, code, options in links:
        kind, side, value, length = truth[prev.pair(u, v)]
        target = (kind, u == side, value, length)
        tag = [kind, int(u != side), value] if kind != "seam_equal" else 0
        indices = [k for k, op in enumerate(options) if prev.base.accepted(op, target)]
        if not indices:
            return None
        mask = sum(1 << k for k in indices)
        accept.append((key, mask))
        for mode in MODES:
            reference = floor(tag, x, y, limits, mode)
            current = floor(code, x, y, limits, mode)
            if len(options) == 1:
                if not (reference and current):
                    flags[mode + "_frozen"] = 1
            elif not reference:
                flags[mode + "_reference"] = 1
            if not (reference and current):
                flags[mode + "_current"] = 1
            allowed = sum(
                1 << k for k in indices if floor(options[k], x, y, limits, mode)
            )
            feasible[mode].append((key, allowed if reference else 0))
    if not combine(accept):
        return None
    good = {}
    for m in MODES:
        good[m] = int(combine(feasible[m]))
        flags[m + "_candidate"] = int(
            not good[m] and not flags[m + "_frozen"] and not flags[m + "_reference"]
        )
    return {**good, **flags}


def prepare(obj, slots, m, grids, codes):
    result = []
    for i, ((a, b, _), (h, j, t), code) in enumerate(
        zip(obj["stitches"], slots, codes, strict=True)
    ):
        if code and code[0] == "gather" and (h, j) in grids and t in grids[h, j][0]:
            opts = [pred.code(m["bank"][h][j][0][t], p) for p in grids[h, j][1]]
            if code not in opts:
                raise ValueError("Current point outside its grid")
            key = (h, j)
        else:
            opts = [code]
            key = (-1, i)
        result.append((tuple(a), tuple(b), key, code, opts))
    return result


def perfect(t):
    cost = 1 - np.asarray(t, dtype=int)
    return int(not cost[prev.base.axis.linear_sum_assignment(cost)].any())


def assigned(p, gt, truth, limits, items, edges, panels):
    a, b = map(search.graph.system, (p, gt))
    left, right = map(search.components, (a, b))
    if len(left) != len(right):
        raise ValueError("Component mismatch")
    masks = {
        k: np.zeros((len(left), len(right)), int)
        for k in (
            "signed",
            "panels",
            "edges",
            "fixed",
            "free",
            "panel_fixed",
            "panel_free",
        )
    }
    for i, src in enumerate(left):
        local = [t for t in items if t[0][0] in src]
        if any(y[0] not in src for _, y, *_ in local):
            raise ValueError("Nonlocal seam")
        for j, dst in enumerate(right):
            for pairs, mapping in search.options(a, b, src, dst):
                result = inspect(
                    [(x, y, mapping[x], mapping[y], *z) for x, y, *z in local],
                    truth,
                    limits,
                )
                if result is None:
                    continue
                masks["signed"][i, j] = 1
                same = all(panels.get(x) == y for x, y in pairs.items())
                if same:
                    masks["panels"][i, j] = 1
                    if all(edges.get(x) == y for x, y in mapping.items()):
                        masks["edges"][i, j] = 1
                for k in MODES:
                    if result[k]:
                        masks[k][i, j] = 1
                        if same:
                            masks["panel_" + k][i, j] = 1
    return {k: perfect(t) for k, t in masks.items()}


def evaluate(m, grids, ref, items, sig):
    row, original, raw, b, v, test = items
    if (
        original["scores"]["joint_aligned"]["complete"]
        != row["scores"]["aligned"]["complete"]
    ):
        raise ValueError("Changed geometric match")
    if any(row["input"][k] != sig[k] for k in prev.ARCHIVES) or row["gather"] != int(
        test["arms"]["joint"] > 0 and test["type"]["gather"]
    ):
        raise ValueError("Input drift")
    z = row["scores"]["center"]
    flag = {
        "changed": row["changed"],
        "gather": row["gather"],
        "complete": row["scores"]["aligned"]["complete"],
        "joint": z["joint"],
    }
    if not (flag["gather"] or flag["changed"]):
        return flag
    obj = raw["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    gt, program = prev.audit.reference(ref)
    truth = prev.audit.expected(gt, program)
    shape = search.metrics.panel_iou_cd(p, gt)
    panels = {x: y for x, y, _ in shape["matching"]["pairs"]}
    edges = {
        (x, i): (y, j)
        for x, y in panels.items()
        for i, j in search.metrics.match_edges(p.panels[x], gt.panels[y]).items()
    }
    limits = intervals(p)
    slots = pred.allocate(b["plans"]["joint"], raw["rules"]["aligned"], m, grids)[0]
    if flag["gather"]:
        seq = prepare(obj, slots, m, grids, v["outputs"]["joint"])
        check = assigned(p, gt, truth, limits, seq, edges, panels)
        if not check["signed"] or check["edges"] > flag["complete"]:
            raise ValueError("Signed witness or geometric transfer drift")
        flag["witness"] = check
    if flag["changed"]:
        codes = row["projection"]["rules"]["center"]
        seq = prepare(obj, slots, m, grids, codes)
        links = [(x, y, edges[x], edges[y], *rest) for x, y, *rest in seq]
        for x, y, u, w, _, code, _ in links:
            kind, side, value, length = truth[prev.pair(u, w)]
            if not prev.base.accepted(code, (kind, u == side, value, length)):
                raise ValueError("Changed command no longer passes")
        check = inspect(links, truth, limits)
        if check is None or (z["joint"] and any(check[k + "_current"] for k in MODES)):
            raise ValueError("False exclusion")
        flag["motion"] = check
    return flag


def summarize(rows, k, name, n):
    if len(rows) != n:
        raise ValueError("Cohort drift")
    return {
        "group": name,
        "n": n,
        **{field: sum(r[k][field] for r in rows) for field in rows[0][k]},
    }


def tables(rows):
    g = [v for v in rows if v["gather"]]
    z = [v for v in rows if v["changed"]]
    witness = [
        summarize(g, "witness", "all", 68),
        summarize([r for r in g if r["complete"]], "witness", "complete", 26),
        summarize([r for r in g if not r["complete"]], "witness", "incomplete", 42),
    ]
    motion = [
        summarize(z, "motion", "all", 23),
        summarize([r for r in z if r["joint"]], "motion", "passed", 5),
        summarize([r for r in z if not r["joint"]], "motion", "failed", 18),
    ]
    return {"gather_assignment.csv": witness, "gather_motion.csv": motion}


def run(root, paired, refs, data, full, published):
    cfg, m = prev.base.old.p.check(root, paired, refs)
    meta = read(root / prev.STUDY / "protocol.json")
    if (
        meta["paired"] != cfg["paired"]
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(prev.__file__))
    ):
        raise ValueError("Wrong geometries")
    grids = pred.fit.law.catalog(root, data, cfg, m)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "source": digest(root / prev.STUDY / "protocol.json"),
        "modules": [
            digest(Path(v.__file__))
            for v in (
                search,
                search.metrics,
                search.graph,
                bounds,
                store,
                pred,
                prev.base,
            )
        ],
        "helpers": signature(
            (
                "score_stitch_program",
                "score_rule_recovery",
                "minimum_seam_radius",
                "seam_reach",
                "predict_bundle_axis",
                "audit_ordered_instructions",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(m, grids, pop[i - 1], items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
