"""Measure reader errors with perfect structural inputs and check equivalent proposals."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated, match, quality, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_cycle_messages import check_command
from grade_panel_inventory import SUBSETS
from inventory_role_support import GRADED
from paired_program_peers import archive
from predict_given_cycles import METHODS, PLAN
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from visual_gather_votes import PAIRING

SEALED = "6fe4e44a8784f3226a50ea1876de83b1d17182a5f14415c3e19462bbd970d008"
MENU = "f36c6caa961c5c78c796a6695ab35fb34e26cfd75fd216fdc5eba11b65f186ee"
TYPES = ("seam_equal", "ease", "gather")


def audit(data, truth, pred):
    check_command(pred["commands"], len(data[1]))
    given = annotated(data, ops=pred["commands"])
    rows = []
    for (a, b, _), short in zip(data[1], pred["shortlist"], strict=True):
        p = given[1][a][2]
        q = truth[1][a][2]
        label = (
            0 if q[0] == "seam_equal" else (1 if q[0] == "ease" else 3) + int(not q[1])
        )
        if len(short) != 5 or sum(short) < 2 or not set(short) <= {0, 1}:
            raise ValueError("Bad class list")
        score = quality(p, q)
        if score != quality(given[1][b][2], truth[1][b][2]):
            raise ValueError("Asymmetric grade")
        rows.append((q[0], p[0], score, short[label]))
    actual = min(x[2] for x in rows)
    level = match(rings(given, True), rings(truth, True))
    if level < actual or actual != match(
        rings(given, False), rings(truth, False), True, True
    ):
        raise ValueError("Invalid correspondence")
    return {"identity": actual, "sewn": level, "edges": rows}


def evaluate(p, menu, previous, ref):
    data = structure(json.loads(ref["geometry_text"]))
    if (
        p["design"] != ref["design_id"]
        or json.loads(json.dumps(data)) != p["graph"]
        or menu["input"][0] != previous["input"][0]
    ):
        raise ValueError("Different input or order")
    truth = annotated(data, truth=expected(*reference(ref)))
    vals = {a: audit(data, truth, p["pred"][a]) for a in METHODS}
    exact = 0
    disagreed = 0
    for r, stage in zip(previous["details"], menu["stages"]["graph"], strict=True):
        if r["exact"]:
            exact += 1
            disagreed += int((stage >= 3) != (vals["graph"]["sewn"] >= 3))
    return {
        "unseen": menu["unseen"],
        "novel": menu["novel"],
        "exact": exact,
        "disagree": disagreed,
        "best": {a: max(menu["stages"][a]) for a in METHODS},
        "measures": vals,
    }


def count(g, a):
    vs = [r["measures"][a] for r in g]
    t = Counter()
    for v in vs:
        errors = sum(x[2] < 3 for x in v["edges"])
        t[
            "zero"
            if not errors
            else "one"
            if errors == 1
            else "two_four"
            if errors <= 4
            else "many"
        ] += 1
        t["short"] += int(all(x[3] for x in v["edges"]))
    return {
        "n": len(g),
        "exact": sum(bool(r["exact"]) for r in g),
        "checks": sum(r["exact"] for r in g),
        "differences": sum(r["disagree"] for r in g),
        **{
            m + "_" + name: sum(
                (r["best"][a] if m == "best" else r["measures"][a][m]) >= k for r in g
            )
            for m in ("best", "sewn", "identity")
            for k, name in enumerate(("kind", "donor", "full"), 2)
        },
        **{k: t[k] for k in ("zero", "one", "two_four", "many", "short")},
    }


def tables(rows):
    counts = []
    edges = []
    for sub, n in SUBSETS:
        g = [r for r in rows if sub == "all" or r[sub]]
        if n != len(g):
            raise ValueError("Wrong cohort size")
        for a in METHODS:
            common = {"subset": sub, "method": a}
            for key, z in [
                ("all", g),
                ("available", [r for r in g if r["best"][a]]),
                ("absent", [r for r in g if not r["best"][a]]),
            ]:
                counts.append({**common, "order": key, **count(z, a)})
            for kind in TYPES:
                vs = [x for r in g for x in r["measures"][a]["edges"] if x[0] == kind]
                edges.append(
                    {
                        **common,
                        "type": kind,
                        "n": len(vs),
                        **{k: sum(x[1] == k for x in vs) for k in TYPES},
                        **{
                            k: sum(x[2] == j for x in vs)
                            for j, k in enumerate(
                                ("wrong_type", "wrong_side", "wrong_value", "pass"), 1
                            )
                        },
                        "short": sum(x[3] for x in vs),
                    }
                )
    return {"given_designs.csv": counts, "given_seams.csv": edges}


def run(paired, refs, root, first, published):
    src = root / "given_cycles"
    pool = root / "cycle_scores"
    prev = root / "inventory_scores"
    out = root / "given_grades"
    m, pf = inputs(src, "all", "predict_given_cycles")
    history, of = inputs(pool, "all", "grade_cycle_messages")
    _, cf = inputs(prev, "all", "grade_inventory_plans")
    if (
        digest(src / "all/done.json") != SEALED
        or digest(pool / "all/done.json") != MENU
        or digest(prev / "all/done.json") != GRADED
        or digest(refs) != history["refs"]
        or digest(paired / "paired.json") != PAIRING
        or digest(PLAN) != m["plan"]
    ):
        raise ValueError("Wrong study")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "paired": PAIRING,
        "pred": SEALED,
        "prev": MENU,
        "refs": digest(refs),
        "helpers": {
            **history["helpers"],
            **signature(
                (
                    "predict_given_cycles",
                    "grade_cycle_messages",
                    "audit_ordered_instructions",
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
        print("Reproduced supplied graph results")
        return
    truth = cohort(paired, refs)

    def one(i, name):
        return {
            "input": sig(name),
            **evaluate(
                checked(src, pf, i),
                checked(pool, of, i),
                checked(prev, cf, i),
                truth[i - 1],
            ),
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
