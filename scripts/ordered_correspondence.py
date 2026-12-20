"""Attribute discordant complete programs to panel assignment and edge assignment."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from agreed_rematching import optimum, rematch
from audit_ordered_instructions import annotated, quality, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from ordered_drawings import STAGES, E, G, P, relative
from paired8_transfer import load_sources
from paired_program_peers import archive, operations
from predict_stitch_program import digest
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import structure

from sewable.eval.sewability import intent_transfer

PLAN = Path("docs/ordered-correspondence.md")
PARENT = "d960080bf1b1dab9ea432968f2f2679f1e40af72be5c2da4ec0defad2b1c336a"
EPS = 1e-8


def witness(a, b, u, v):
    if len(a) != len(b):
        return None
    seen = {}
    panels = {}
    used = set()
    stack = [(u, v)]
    valid = True
    while stack:
        x, y = stack.pop()
        if x in seen:
            if seen[x] != y:
                return None
            continue
        if y in used or panels.setdefault(x[0], y[0]) != y[0]:
            return None
        seen[x] = y
        used.add(y)
        nx, mx, cx, lx = a[x]
        ny, my, cy, ly = b[y]
        if cx != cy:
            return None
        stack.append((nx, ny))
        if mx is not None:
            valid &= quality(lx, ly) == 4
            stack.append((mx, my))
    if len(seen) != len(a) or len(set(panels.values())) != len(panels):
        raise ValueError("Nonbijective component")
    return panels, valid


def minima(pred, truth, geom):
    """Root images enumerate local maps. Distinct components share no panel costs."""
    n = len(pred)
    if n != len(truth):
        raise ValueError("Missing component")
    matrices = np.full((3, n, n), np.inf)
    maps = {}
    for i, a in enumerate(pred):
        hist = Counter(x[2] for x in a.values())
        u = min(a, key=lambda v: (hist[a[v][2]], v))
        for j, b in enumerate(truth):
            for v in sorted(b):
                if a[u][2] != b[v][2]:
                    continue
                found = witness(a, b, u, v)
                if not found:
                    continue
                panels, valid = found
                cost = sum(
                    geom["cost"][geom["source"][x], geom["target"][y]]
                    for x, y in sorted(panels.items())
                )
                keep = all(geom["panels"][x] == y for x, y in panels.items())
                for k, allowed in enumerate((True, valid, valid and keep)):
                    if allowed and cost < matrices[k, i, j]:
                        matrices[k, i, j] = cost
                        maps[k, i, j] = panels
    base = optimum(geom["cost"])[0]
    out = []
    for k, m in enumerate(matrices):
        try:
            total, edges = optimum(m)
        except ValueError:
            if k != 2:
                raise
            out.append(None)
            continue
        chosen = {x: y for i, j in edges for x, y in maps[k, i, j].items()}
        if len(chosen) != len(geom["panels"]) or total < base - EPS:
            raise ValueError("Panel optimum drift")
        out.append((max(0.0, total - base), chosen))
    if out[0][0] > out[1][0] + EPS or (out[2] is not None and out[1][0] > EPS):
        raise ValueError("Inconsistent minimum")
    return out


def measure(text, arm, cmd, original, ref):
    p = parse_output(text, arm)[0]
    gt, graph = reference(ref)
    labels = expected(gt, graph)
    src = structure(json.loads(text))
    target = structure(json.loads(ref["geometry_text"]))
    geom = rematch(p, gt, graph)
    if json.loads(json.dumps(geom["after"])) != original:
        raise ValueError("Different geometric assignment")
    initial = score(labels, src[1], cmd, geom["after"])["all"]
    if initial["full_rule"]:
        raise ValueError("Expected geometric miss")
    a = rings(annotated(src, ops=relative(src, cmd)), False)
    b = rings(annotated(target, truth=labels), False)
    (sg, sm), (cg, cm), fixed = minima(a, b, geom)

    def replay(pm):
        pairs = [
            (x, y, float(geom["cost"][geom["source"][x], geom["target"][y]]))
            for x, y in pm.items()
        ]
        tr = intent_transfer(p, gt, graph, matching={"pairs": pairs})[1]["per_stitch"]
        return score(labels, src[1], cmd, tr)["all"]["full_rule"]

    return {
        "incomplete": int(not initial["complete"]),
        "structure_tie": int(sg <= EPS),
        "program_tie": int(cg <= EPS),
        "same_panels": int(fixed is not None),
        "command_premium": int(cg > sg + EPS),
        "structure_replay": replay(sm),
        "program_replay": replay(cm),
        "structure_mm": sg,
        "program_mm": cg,
    }


def tables(rows):
    result = []
    for key in (E, P, G):
        both = [r["results"][key] for r in rows]
        missing = [v["cost"] for v in both if "cost" in v]
        c = {"method": key, "structural_only": len(missing)}
        for k in (
            "incomplete",
            "structure_tie",
            "program_tie",
            "same_panels",
            "command_premium",
            "structure_replay",
            "program_replay",
        ):
            c[k] = sum(v[k] for v in missing)
        for k in ("structure_mm", "program_mm"):
            gaps = [v[k] for v in missing if v[k] > EPS]
            c["median_positive_" + k] = round(float(np.median(gaps)), 6) if gaps else ""
            c["max_" + k] = round(max(gaps, default=0), 6)
        for name, joint in (("map_only", False), ("joint_only", True)):
            others = [v for v in both if "first" in v and (not joint or v["joint"])]
            c[name] = len(others)
            for k in STAGES:
                c[name + "_" + k] = sum(v["first"] == k for v in others)
            c[name + "_sewn"] = sum(v["sewn"] for v in others)
        result.append(c)
    return {"ordered_costs.csv": result}


def run(val, adr, refs, root, first, published):
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    src = root / "ordered_drawings"
    out = root / "ordered_costs"
    meta, idx = inputs(src, "all", "ordered_drawings")
    if (
        digest(src / "all/done.json") != PARENT
        or meta["drawings"] != hashes
        or meta["refs"] != digest(refs)
    ):
        raise ValueError("Sources changed")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "parent": PARENT,
        "helpers": {
            **meta["helpers"],
            **signature(("agreed_rematching", "ordered_drawings")),
        },
        "modules": [
            digest(Path("sewable/eval") / k) for k in ("metrics.py", "sewability.py")
        ],
    }
    if published:
        rec, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        if rec != stamp or any(
            r["input"] != idx[f"case_{i:03d}.json"] for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive drift")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Table drift")
        print("Reproduced ordered costs")
        return

    def one(i, name):
        prev = checked(src, idx, i)
        results = {}
        d, g, s = source(i)
        if s != prev["input"][0]:
            raise ValueError("Different rank")
        for key in (E, P, G):
            r = prev["results"][key]
            arm, policy = key.split("_")
            item = {}
            if r["full_rule"] and not r["exact_full"]:
                item = {
                    "first": next(k for k in STAGES if not r["exact_" + k]),
                    "sewn": r["sewn_full"],
                    "joint": r["joint"],
                }
            elif r["exact_full"] and not r["full_rule"]:
                cmd = operations(d["drawings"][arm], policy)
                item = {
                    "cost": measure(
                        texts[arm][i - 1],
                        arm,
                        cmd,
                        g["proof"][arm]["initial"],
                        truth[i - 1],
                    )
                }
            results[key] = item
        return {"input": idx[name], "results": results}

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    if not first:
        print("ordered_costs.csv", digest(folder / "ordered_costs.csv"))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
