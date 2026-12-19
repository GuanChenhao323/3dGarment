"""Check whether changing gather values displaces unrelated panel assignments."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from agreed_uncertainty import GRADE
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_agreed_values import DRAWS, reason
from paired8_transfer import load_sources, parse_output, private, reconstruct, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature
from shared_targets import strict

from sewable.eval.metrics import UNMATCHED_COST, _geoms, chamfer_2d
from sewable.eval.sewability import intent_transfer

PLAN = Path("docs/agreed-rematching.md")


def optimum(cost):
    a, b = linear_sum_assignment(cost)
    return float(cost[a, b].sum()), list(zip(a, b, strict=True))


def penalty(cost, must):
    must = set(must)
    a, b = zip(*must, strict=True)
    if len(set(a)) != len(a) or len(set(b)) != len(b):
        raise ValueError("Conflicting constraints")
    rest = np.delete(np.delete(cost, list(a), axis=0), list(b), axis=1)
    gap = float(sum(cost[i, j] for i, j in must) + optimum(rest)[0] - optimum(cost)[0])
    if gap < -1e-8:
        raise ValueError("Inconsistent minimum")
    return max(0.0, gap)


def rematch(p, gt, graph):
    a, b = (_geoms(v, 2.0, "centroid") for v in (p, gt))
    cost = np.array([[chamfer_2d(i.samples, j.samples) for j in b] for i in a])
    cost = np.where(np.isfinite(cost), cost, UNMATCHED_COST)
    matches = [(a[i].name, b[j].name, cost[i, j]) for i, j in optimum(cost)[1]]
    info = intent_transfer(p, gt, graph, matching={"pairs": matches})[1]
    return {
        "panels": {i: j for i, j, c in matches},
        "after": info["per_stitch"],
        "cost": cost,
        "source": {v.name: i for i, v in enumerate(a)},
        "target": {v.name: i for i, v in enumerate(b)},
    }


def replay(row, draw, grade, proposal, text, ref):
    changes = []
    for target in row["targets"]:
        if target["kind"] != "seam_equal" or strict(target["P"]) == strict(target["X"]):
            continue
        winner, loser = ("P", "X") if strict(target["P"]) else ("X", "P")
        if reason(target[loser]) == "mapping":
            if target["changed"]:
                raise ValueError("Changed equality")
            changes.append((pair(*target["ref"]), winner, loser))
    if not changes:
        return []
    variants = draw["drawings"]["program"]["variants"]
    x = proposal["use"]
    p = parse_output(text, "program")[0]
    shapes = {
        "P": reconstruct(p, variants, "procedure")[0],
        "X": reconstruct(
            p, ({"new": proposal["solution"]} if x == "new" else variants), x
        )[0],
    }
    truth = reference(ref)
    checks = {k: rematch(v, *truth) for k, v in shapes.items()}
    initial = {
        pair(*v["gt"]): v for v in grade["proof"]["program"]["initial"] if v["gt"]
    }
    result = []
    for key, winner, loser in changes:
        link = initial[key]
        j = link["stitch"]
        if any(
            (z["after"][j]["gt"] == link["gt"]) != (k == winner)
            for k, z in checks.items()
        ):
            raise ValueError("Changed rematch")
        stitch = p.stitches[j]
        required = {
            (u[0], v[0]) for u, v in zip((stitch.a, stitch.b), link["gt"], strict=True)
        }
        check = checks[loser]
        panels = any(check["panels"].get(k) != v for k, v in required)
        gap = None
        if panels:
            gap = penalty(
                check["cost"],
                [(check["source"][k], check["target"][v]) for k, v in required],
            )
        moved = max(
            float(
                np.abs(
                    shapes["P"].panels[k].vertices - shapes["X"].panels[k].vertices
                ).max()
            )
            for k, _ in required
        )
        kept = any(v["gt"] and pair(*v["gt"]) == key for v in check["after"])
        result.append(
            {
                "winner": winner,
                "index": j,
                "panel": panels,
                "penalty": gap,
                "unchanged": moved <= 1e-8,
                "peak": moved,
                "kept": kept,
            }
        )
    return result


def tables(rows):
    result = []
    for label in ("all", "X", "P"):
        groups = [
            [x for x in r["events"] if label == "all" or x["winner"] == label]
            for r in rows
        ]
        events = [e for g in groups for e in g]
        if len(events) != {"all": 200, "X": 94, "P": 106}[label]:
            raise ValueError("Unexpected transition count")
        gaps = [e["penalty"] for e in events if e["panel"]]
        result.append(
            {
                "winner": label,
                "designs": sum(bool(g) for g in groups),
                "n": len(events),
                "panel": len(gaps),
                "edge": len(events) - len(gaps),
                "unchanged": sum(e["unchanged"] for e in events),
                "still_paired": sum(e["kept"] for e in events),
                "ties": sum(x <= 1e-8 for x in gaps),
                "within_01": sum(x <= 0.1 for x in gaps),
                "within_1": sum(x <= 1 for x in gaps),
                "median_penalty_mm": round(median(gaps), 6) if gaps else "",
            }
        )
    return {"agreed_rematching.csv": result}


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "agreed_rematching"
    pred = root / "agreed_values"
    base = root / "grade_agreed_values"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    if (
        digest(pred / "all/done.json") != DRAWS
        or digest(base / "all/done.json") != GRADE
    ):
        raise ValueError("Archive drift")
    _, pi = inputs(pred, "all", "project_agreed_values")
    _, bi = inputs(base, "all", "grade_agreed_values")
    names = root / "shared_targets"
    _, ni = inputs(names, "all", "shared_targets")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "refs": digest(refs),
        "draws": DRAWS,
        "base": GRADE,
        "helpers": signature(
            (
                "project_agreed_values",
                "shared_targets",
                "paired8_transfer",
                "paired_program_peers",
                "grade_agreed_values",
                "agreed_uncertainty",
            )
        ),
        "modules": {
            k: digest(Path("sewable/eval", k + ".py"))
            for k in ("metrics", "sewability")
        },
    }

    def one(i, name):
        d, g, sig = source(i)
        rec = checked(pred, pi, i)
        row = checked(base, bi, i)
        if row["input"] != [pi[name], ni[name]] or sig["draw8"] != rec["input"]:
            raise ValueError("Unpaired input")
        labeled = checked(names, ni, i)
        for t, original in zip(row["targets"], labeled["targets"], strict=True):
            if any(t[k] != original[k] for k in ("kind", "nonmodal", "P", "E")):
                raise ValueError("Target order drift")
            t["ref"] = original["ref"]
        return {
            "input": [pi[name], bi[name]],
            "events": replay(row, d, g, rec, texts["program"][i - 1], truth[i - 1]),
        }

    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, index, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    path = out / ("first" if first else "all")
    for p in sorted(path.glob("*.csv")):
        print(p.name, digest(p))
    print(digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
