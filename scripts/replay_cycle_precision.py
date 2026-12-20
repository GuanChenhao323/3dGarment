"""Replay all Graph assignments in double precision and compare equivalent boundaries."""

import argparse
import json
from pathlib import Path

import torch
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_given_cycles import GRADED, MENU
from grade_panel_inventory import SUBSETS
from paired_program_peers import archive
from predict_cycle_messages import PROPOSALS, split
from predict_given_cycles import FIT
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_cycle_messages import Model, decode, encode, load, pack, setup
from visual_gather_votes import PAIRING, features

PLAN = Path("docs/cycle-shape.md")
SUPPLIED = "4eed3cbce053a81d1ee028c0475f3e0d2f27778659a3072aba34b21e1d750725"


def batch64(rows):
    x, ids, count = pack(rows)
    return x.double(), ids, count.double()


def tables(rows):
    out = []
    for sub, n in SUBSETS:
        g = [r for r in rows if sub == "all" or r[sub]]
        if n != len(g):
            raise ValueError("Subset changed")
        for source in ("supplied", "every", "base", "any"):
            pairs = []
            for r in g:
                if source == "supplied":
                    pairs.append(r["supplied"])
                elif source == "every":
                    pairs.extend(r["levels"])
                elif source == "base":
                    pairs.append(r["levels"][0])
                else:
                    pairs.append([max(x) for x in zip(*r["levels"], strict=True)])
            for j, key in enumerate(("kind", "donor", "full"), 2):
                out.append(
                    {
                        "subset": sub,
                        "source": source,
                        "metric": key,
                        "n": len(pairs),
                        "before": sum(a >= j for a, b in pairs),
                        "after": sum(b >= j for a, b in pairs),
                        "gains": sum(a < j <= b for a, b in pairs),
                        "losses": sum(b < j <= a for a, b in pairs),
                        "exact_plans": sum(r["exact"] for r in g),
                        "mismatches": sum(r["mismatches"] for r in g),
                    }
                )
    return {"precision_cycles.csv": out}


@torch.no_grad()
def run(feat, paired, refs, root, first, published):
    setup()
    out = root / "cycle_precision"
    sets = (
        ("inventory_plans", "generate_inventory_plans", PROPOSALS),
        ("inventory_scores", "grade_inventory_plans", GRADED),
        ("cycle_scores", "grade_cycle_messages", MENU),
        ("given_grades", "grade_given_cycles", SUPPLIED),
    )
    indexes = []
    for src, script, seal in sets:
        history, idx = inputs(root / src, "all", script)
        if digest(root / src / "all/done.json") != seal:
            raise ValueError("Archive drift")
        indexes.append(idx)
    load(paired, root)
    folder = root / "cycle_fit/all"
    if (
        digest(folder / "done.json") != FIT
        or digest(refs) != history["refs"]
        or digest(paired / "paired.json") != PAIRING
    ):
        raise ValueError("Wrong cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "sources": [x[-1] for x in sets],
        "fit": FIT,
        "helpers": {
            **history["helpers"],
            **signature(
                ("grade_given_cycles", "train_cycle_messages", "predict_given_cycles")
            ),
        },
    }

    def sig(name):
        return [idx[name] for idx in indexes]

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
        print("Reproduced cycle precision checks")
        return
    truth = cohort(paired, refs)

    q = torch.from_numpy(features(feat)[1]).float().double()
    net = Model()
    net.load_state_dict(
        torch.load(folder / "graph.pt", weights_only=True, map_location="cpu")
    )
    net = net.double().eval()

    def one(i, name):
        plans, grade, scores, sup = [
            checked(root / k[0], f, i) for k, f in zip(sets, indexes, strict=True)
        ]
        ref = truth[i - 1]
        target = structure(json.loads(ref["geometry_text"]))
        items = [named(p) for p in plans["plans"]]

        def infer(group):
            return split(
                decode(
                    *net(
                        q[i - 1 : i].expand(len(group), -1),
                        batch64([encode(v) for v in group]),
                        "graph",
                    )
                ),
                [len(v[1]) for v in group],
            )

        fixed = infer([target])[0]
        allops = infer(items)
        goal = rings(annotated(target, truth=expected(*reference(ref))), True)

        def level(t, op):
            return match(rings(annotated(t, ops=op), True), goal)

        actual = level(target, fixed)
        levels = []
        exact = fail = 0
        for data, ops, old, r in zip(
            items, allops, scores["stages"]["graph"], grade["details"], strict=True
        ):
            stage = level(data, ops) if r["oriented"] else 0
            levels.append([old, stage])
            if r["exact"]:
                exact += 1
                fail += int(actual != stage)
        if exact != sup["exact"] or fail:
            raise ValueError("Unstable signed boundary score")
        return {
            "input": sig(name),
            "unseen": scores["unseen"],
            "novel": scores["novel"],
            "exact": exact,
            "mismatches": fail,
            "supplied": [sup["measures"]["graph"]["sewn"], actual],
            "levels": levels,
            "commands": fixed,
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
