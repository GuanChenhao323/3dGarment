"""Compare sealed command predictions on identical generator-selected sewing cycles."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_panel_inventory import SUBSETS
from inventory_role_support import GRADED
from paired_program_peers import archive
from predict_cycle_messages import METHODS, PLAN, PROPOSALS
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from visual_gather_votes import PAIRING

SEALED = "94f6ea017e49c91e7f9280f87ee04f223486bdef7aa65082afe86e17841ff045"
ARMS = ("original", *METHODS)
FIELDS = ("oriented", "kind", "donor", "full")
SOURCES = ("base", "anonymous", "any")


def check_command(commands, n):
    if len(commands) != n:
        raise ValueError("Missing instruction")
    for cmd in commands:
        if cmd == 0:
            continue
        kind, side, value = cmd
        if (
            side not in (0, 1)
            or kind not in ("ease", "gather")
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError("Malformed command")


def evaluate(p, old, pred, ref):
    plans = p["plans"]
    ops = pred["commands"]
    if (
        set(ops) != set(METHODS)
        or any(len(v) != len(plans) for v in ops.values())
        or p["choice"] != old["selected"]
        or old["input"][0] != pred["input"]
    ):
        raise ValueError("Pool drift")
    goal = rings(
        annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        ),
        True,
    )
    stages = {a: [] for a in ARMS}
    for j, (plan, prior) in enumerate(zip(plans, old["details"], strict=True)):
        data = named(plan)
        for a in ARMS:
            cmd = plan["operations"] if a == "original" else ops[a][j]
            check_command(cmd, len(data[1]))
            # Commands cannot alter the frozen graph. A failed order disqualifies every arm.
            level = 0
            if prior["oriented"]:
                level = match(rings(annotated(data, ops=cmd), True), goal)
                if not 1 <= level <= 4:
                    raise ValueError("Order changed")
            if a == "original" and any(
                (level >= k) != prior[f] for k, f in enumerate(FIELDS, 1)
            ):
                raise ValueError("Original replay failed")
            stages[a].append(level)
    return {
        "unseen": old["unseen"],
        "novel": old["novel"],
        "choice": p["choice"],
        "stages": stages,
    }


def gate(idx):
    def get(m, f="donor", subset="all", source="base"):
        return idx[subset, source, m][f]

    g = get("graph")
    delta = get("graph", "full") - get("original", "full")
    novel = {
        k: get(k, "donor", "novel", "any") - get("original", "donor", "novel", "any")
        for k in METHODS
    }
    advance = delta >= 5 and g >= get("original") and g > max(get("shift"), get("dark"))
    return {
        "full_delta": delta,
        **{"vs_" + m: g - get(m) for m in ARMS if m != "graph"},
        "advance": int(advance),
        "message_gain": int(advance and g > get("local")),
        **{"novel_any_" + m: v for m, v in novel.items()},
        "rank_graph": int(novel["graph"] >= 3),
        "stop_widening": int(max(novel.values()) < 3),
    }


def tables(rows):
    counts = []
    effects = []
    rng = np.random.default_rng(1212)
    for sub, n in SUBSETS:
        g = [r for r in rows if sub == "all" or r[sub]]
        if len(g) != n:
            raise ValueError("Subset drift")
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        for src in SOURCES:
            common = {"subset": sub, "source": src}
            scores = {}
            for a in ARMS:
                levels = np.array(
                    [
                        max(r["stages"][a])
                        if src == "any"
                        else r["stages"][a][r["choice"][src]]
                        for r in g
                    ]
                )
                scores[a] = (levels[:, None] >= np.arange(1, 5)).astype(int)
                counts.append(
                    {
                        **common,
                        "method": a,
                        "n": n,
                        **dict(zip(FIELDS, map(int, scores[a].sum(0)), strict=True)),
                    }
                )
            for a in ARMS:
                if a == "graph":
                    continue
                diff = scores["graph"] - scores[a]
                if diff[:, 0].any():
                    raise ValueError("Different order eligibility")
                lo, hi = np.percentile(w @ diff, [2.5, 97.5], axis=0)
                for j, f in enumerate(FIELDS[1:], 1):
                    d = diff[:, j]
                    effects.append(
                        {
                            **common,
                            "control": a,
                            "metric": f,
                            "delta": int(d.sum()),
                            "gain": int(sum(d > 0)),
                            "loss": int(sum(d < 0)),
                            "lo": round(float(lo[j]), 3),
                            "hi": round(float(hi[j]), 3),
                        }
                    )
    idx = {(r["subset"], r["source"], r["method"]): r for r in counts}
    return {
        "cycle_scores.csv": counts,
        "cycle_effects.csv": effects,
        "cycle_gate.csv": [gate(idx)],
    }


def run(paired, refs, root, first, published):
    src = root / "inventory_plans"
    prev = root / "inventory_scores"
    pred = root / "cycle_predictions"
    out = root / "cycle_scores"
    _, pf = inputs(src, "all", "generate_inventory_plans")
    history, of = inputs(prev, "all", "grade_inventory_plans")
    m, cf = inputs(pred, "all", "predict_cycle_messages")
    if (
        digest(src / "all/done.json") != PROPOSALS
        or digest(prev / "all/done.json") != GRADED
        or digest(pred / "all/done.json") != SEALED
        or m["plan"] != digest(PLAN)
        or history["refs"] != digest(refs)
        or digest(paired / "paired.json") != PAIRING
    ):
        raise ValueError("Wrong study")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "paired": PAIRING,
        "pred": SEALED,
        "prev": GRADED,
        "refs": digest(refs),
        "helpers": {
            **history["helpers"],
            **signature(
                (
                    "inventory_role_support",
                    "grade_inventory_plans",
                    "predict_cycle_messages",
                    "train_cycle_messages",
                )
            ),
        },
    }

    def sig(name):
        return [pf[name], of[name], cf[name]]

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
        print("Reproduced cycle command results")
        return
    truth = cohort(paired, refs)

    def one(i, name):
        q = checked(pred, cf, i)
        if q["input"] != pf[name]:
            raise ValueError("Wrong proposal digest")
        return {
            "input": sig(name),
            **evaluate(checked(src, pf, i), checked(prev, of, i), q, truth[i - 1]),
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
