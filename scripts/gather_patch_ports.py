"""Test whether the unedited part of a signed panel witness keeps its edge positions."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from gather_panel_radius import ARMS, PLANS, remove
from paired_program_peers import archive
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from select_by_draft import draft, predictions
from stitch_topology import contour_key, structure

PLAN = Path("docs/gather-patch-ports.md")
RADIUS = "6bc92f31410edf84c1d486338d7e996b238a70f7a0edb7161f9a338f1268ad7b"
POLICIES = ("runs", "fixed", "marked_runs", "marked_fixed")


def mark(g, drop):
    sizes, links = remove(g, drop)
    if min(sizes.values(), default=3) < 3:
        raise ValueError("Nonphysical panel size")
    for i, (a, b, _) in enumerate(g[1]):
        if (a[0] in drop) != (b[0] in drop):
            node = ("port", i)
            if node in sizes:
                raise ValueError("Stub collision")
            sizes[node] = 1
            links.append((b if a[0] in drop else a, (node, 0), 0))
    return sizes, links


def variants(g, n, limit):
    for drop in combinations(sorted(g[0]), n):
        graph = remove(g, drop)
        kept = len(graph[1])
        if 2 * kept < limit or not kept:
            continue
        marked = mark(g, drop)
        yield (
            drop,
            kept,
            {
                mode: contour_key(
                    *(marked if mode.startswith("marked") else graph),
                    collapse=mode.endswith("runs"),
                )
                for mode in POLICIES
            },
        )


def search(g, t):
    limit = max(len(g[1]), len(t[1]))
    delta = len(g[0]) - len(t[0])
    proof = {}
    for a in range(max(0, delta), min(2, 2 + delta) + 1):
        b = a - delta
        bank = {}
        for drop, n, keys in variants(g, a, limit):
            for k, v in keys.items():
                bank.setdefault((k, n, v), drop)
        if not bank:
            continue
        for add, n, keys in variants(t, b, limit):
            for k, v in keys.items():
                if (k, n, v) in bank and k not in proof:
                    proof[k] = {"pred": bank[k, n, v], "target": add, "kept": n}
        if len(proof) == len(POLICIES):
            break
    if ("marked_fixed" in proof and len(proof) != 4) or (proof and "runs" not in proof):
        raise ValueError("Inconsistent witnesses")
    return proof


def tables(rows):
    groups = {
        "missing": [r for r in rows if r["missing"]],
        "joint_missing": [r for r in rows if r["joint_missing"]],
        "novel_missing": [r for r in rows if r["missing"] and r["novel"]],
    }
    if [len(groups[k]) for k in groups] != [220, 135, 39]:
        raise ValueError("Wrong partition")
    table = []
    for tag, group in groups.items():
        for arm in (*ARMS, "either", "all"):
            table.append(
                {
                    "support": tag,
                    "arm": arm,
                    "n": len(group),
                    **{
                        k: sum(r["scores"][arm][k] for r in group)
                        for k in ("oriented", "two", *POLICIES)
                    },
                }
            )
    base = next(r for r in table if r["arm"] == "either" and r["support"] == "missing")
    if base["two"] != 56:
        raise ValueError("Wrong 8B bound")
    choice = (
        "fixed" if base["fixed"] >= 28 else "runs" if base["runs"] >= 28 else "topology"
    )
    return {
        "gather_patch_ports.csv": table,
        "gather_patch_decision.csv": [
            {"original": 56, "minimum": 28, "decision": choice}
        ],
    }


def run(data, val, refs, root, first, published):
    info, texts = predictions(val)
    src = root / "gather_radius"
    plans = root / "plans"
    if (
        digest(src / "all/done.json") != RADIUS
        or digest(plans / "all/done.json") != PLANS
    ):
        raise ValueError("Wrong prior study")
    meta, rf = inputs(src, "all", "gather_panel_radius")
    _, pf = inputs(plans, "all", "plan_conditional_links")
    if meta["refs"] != digest(refs) or meta["paired"] != digest(data / "paired.json"):
        raise ValueError("Wrong reference")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "prior": RADIUS,
        "plans": PLANS,
        "helpers": {**meta["helpers"], **signature(("gather_panel_radius",))},
    }
    out = root / "gather_ports"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        if old != stamp or any(
            r["input"] != rf[f"case_{i:03d}.json"] for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Different inputs")
        for k, v in tables(rows).items():
            if any(
                render(v) != p.read_bytes()
                for p in (out / "all" / k, Path("reports") / k)
            ):
                raise ValueError("Changed summaries")
        print("Verified exposed port and fixed contour counts")
        return
    truth = cohort(data, refs)

    def evaluate(i, name):
        old = checked(src, rf, i)
        prev = old["scores"]
        miss = int(old["miss"] and prev["either"]["stage"] < 5)
        z = {
            "input": rf[name],
            "missing": miss,
            "joint_missing": int(miss and prev["menu"]["stage"] < 5),
            "novel": old["novel"],
            "scores": {},
            "proof": {},
        }
        if not miss:
            return z
        if (
            info["cases"][i - 1]["design_id"] != truth[i - 1]["design_id"]
            or old["input"][1] != pf[name]
        ):
            raise ValueError("Rank drift")
        t = structure(json.loads(truth[i - 1]["geometry_text"]))
        for arm in ARMS:
            r = prev[arm]
            proof = {}
            if r["two"]:
                g = (
                    shape(checked(plans, pf, i)["plans"]["joint"]["actions"])
                    if arm == "menu"
                    else draft(texts[arm][i - 1], arm)
                )
                proof = search(g, t)
                if r["exact"] and "marked_fixed" not in proof:
                    raise ValueError("Missed exact")
            z["proof"][arm] = proof
            z["scores"][arm] = {
                "two": r["two"],
                "oriented": r["oriented"],
                **{k: int(k in proof) for k in POLICIES},
            }
        for key, arms in (("either", ARMS[:2]), ("all", ARMS)):
            z["scores"][key] = {
                k: max(z["scores"][a][k] for a in arms) for k in z["scores"][arms[0]]
            }
        return z

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "val", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
