"""Evaluate archived multiset readouts against held-out development sewing graphs."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from generate_inventory_plans import METHODS, PLAN, choose
from grade_panel_inventory import SUBSETS
from ordered_correspondence import PARENT
from paired_program_peers import archive
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from visual_gather_votes import PAIRING

SEALED = "6ca10f215373ef45a19d8624fa726a1c72e2253bfc971061134c9cad52274930"
FIELDS = (
    "valid",
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "kind",
    "donor",
    "full",
)
PRIMARY = "anonymous"


def evaluate(v, old, ref):
    plans = v["plans"]
    if (
        choose(plans) != v["choice"]
        or v["choice"]["base"] != 0
        or len(plans) != 1 + v["singles"] + v["doubles"]
        or len({tuple(map(tuple, p["edit"])) for p in plans}) != len(plans)
    ):
        raise ValueError("Changed proposal pool")
    target = structure(json.loads(ref["geometry_text"]))
    goal = rings(annotated(target, truth=expected(*reference(ref))), True)
    details = []
    for p in plans:
        data = named(p)
        z = compare(data, target)
        if z["oriented"]:
            level = match(rings(annotated(data, ops=p["operations"]), True), goal)
            if level < 1:
                raise ValueError("Inconsistent sewing order")
        else:
            level = 0
        details.append(
            {
                **{f: z[f] for f in FIELDS[:7]},
                "kind": int(level >= 2),
                "donor": int(level >= 3),
                "full": int(level >= 4),
            }
        )
    for a, b in zip(
        ("oriented", "kind", "donor", "full", "exact"),
        ("sewn_order", "sewn_kind", "sewn_donor", "sewn_full", "exact_order"),
        strict=True,
    ):
        if details[0][a] != old["results"]["typed"][b]:
            raise ValueError("Original planner drift")
    choices = {m: details[j] for m, j in v["choice"].items()}
    for k, last in (("any_single", v["singles"] + 1), ("any", len(plans))):
        choices[k] = {f: max(r[f] for r in details[:last]) for f in FIELDS}
    return {
        "group": old["group"],
        "unseen": old["unseen"],
        "novel": old["novel"],
        "singles": v["singles"],
        "doubles": v["doubles"],
        "details": details,
        "selected": v["choice"],
        "scores": choices,
    }


def gate(idx, method):
    a = idx["all", method]
    b = idx["all", "base"]
    gained = idx["novel", method]["oriented"] - idx["novel", "base"]["oriented"]
    compare_to = max(idx["all", m]["oriented"] for m in ("prior", "shift"))
    return {
        "method": method,
        "novel_gain": gained,
        "full_gain": a["full"] - b["full"],
        "exact_gain": a["exact"] - b["exact"],
        "vs_controls": a["oriented"] - compare_to,
        "advance": int(
            gained >= 2
            and a["full"] >= b["full"]
            and a["exact"] >= b["exact"]
            and a["oriented"] > compare_to
        ),
    }


def tables(rows):
    counts = []
    effects = []
    rng = np.random.default_rng(1212)
    for sub, n in SUBSETS:
        g = [r for r in rows if sub == "all" or r[sub]]
        if n != len(g):
            raise ValueError("Wrong subset")
        vals = {
            m: np.array([[r["scores"][m][f] for f in FIELDS] for r in g])
            for m in (*METHODS, "any_single", "any")
        }
        for k, arr in vals.items():
            counts.append(
                {
                    "subset": sub,
                    "method": k,
                    "n": n,
                    **dict(zip(FIELDS, map(int, arr.sum(0)), strict=True)),
                    "menu": sum(
                        1 + r["singles"] + (0 if k == "any_single" else r["doubles"])
                        for r in g
                    ),
                    "switch": sum(r["selected"][k] > 0 for r in g)
                    if k in METHODS
                    else "",
                    "double": sum(r["selected"][k] > r["singles"] for r in g)
                    if k in METHODS
                    else "",
                }
            )
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        for k in METHODS:
            if k == PRIMARY:
                continue
            a = vals[PRIMARY] - vals[k]
            lo, hi = np.percentile(w @ a, [2.5, 97.5], axis=0)
            for j, f in enumerate(FIELDS):
                effects.append(
                    {
                        "subset": sub,
                        "control": k,
                        "metric": f,
                        "delta": int(a[:, j].sum()),
                        "gain": int(sum(a[:, j] > 0)),
                        "loss": int(sum(a[:, j] < 0)),
                        "lo": round(float(lo[j]), 3),
                        "hi": round(float(hi[j]), 3),
                    }
                )
    idx = {(r["subset"], r["method"]): r for r in counts}
    return {
        "inventory_plans.csv": counts,
        "inventory_pairs.csv": effects,
        "inventory_gate.csv": [gate(idx, k) for k in (PRIMARY, "structure", "named")],
    }


def run(paired, refs, root, first, published):
    src = root / "inventory_plans"
    prev = root / "ordered_drawings"
    out = root / "inventory_scores"
    m, pf = inputs(src, "all", "generate_inventory_plans")
    history, of = inputs(prev, "all", "ordered_drawings")
    if (
        digest(src / "all/done.json") != SEALED
        or digest(prev / "all/done.json") != PARENT
        or history["refs"] != digest(refs)
        or digest(paired / "paired.json") != PAIRING
        or m["plan"] != digest(PLAN)
    ):
        raise ValueError("Wrong development study")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "paired": PAIRING,
        "pred": SEALED,
        "prev": PARENT,
        "refs": digest(refs),
        "helpers": {
            **history["helpers"],
            **signature(
                (
                    "generate_inventory_plans",
                    "grade_panel_inventory",
                    "ordered_correspondence",
                    "score_prefix_beam",
                    "audit_sewn_order",
                )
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
        print("Reproduced inventory planning results")
        return
    truth = cohort(paired, refs)

    def one(i, name):
        return {
            "input": sig(name),
            **evaluate(checked(src, pf, i), checked(prev, of, i), truth[i - 1]),
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
