"""Grade sealed whole and spliced proposals with the original anonymous tests."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from audit_sewn_order import levels
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config
from generate_connected_donors import MODES, PLAN, join, library, make_reader
from grade_cycle_options import OLD
from grade_panel_inventory import SUBSETS
from paired_program_peers import archive
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

SEALED = "489410243a66bf111cb2f068fd5143dbb40d9d9f9828a4d25cfcdce8dbd5b8d2"
FIELDS = ("incidence", "oriented", "roles", "exact", "exact_roles")
METHODS = ("top", "intact", *MODES)


def evaluate(record, bank, pieces, target, goals):
    near = record["neighbors"]
    if (
        len(set(near)) != len(near)
        or len(near) != 64
        or not 0 <= min(near) <= max(near) < len(bank)
    ):
        raise ValueError("Donor list")

    def score(plan):
        z = levels(plan[:2], target)
        z["roles"] = z["exact_roles"] = 0
        if z["oriented"]:
            ann = annotated(plan[:2], ops=plan[2])
            for sewn, key in [(True, "roles"), (False, "exact_roles")]:
                if sewn or z["exact"]:
                    level = match(rings(ann, sewn), goals[sewn])
                    if not level:
                        raise ValueError("Inconsistent assignment")
                    z[key] = int(level >= 3)
        return [z[k] for k in FIELDS]

    whole = [score(bank[j]) for j in near]

    def best(rows):
        return dict(zip(FIELDS, map(max, zip(*rows, strict=True)), strict=True))

    report = {"intact": best(whole), "top": best(whole[:1])}
    seeds = {contour_key(*bank[j][:2]) for j in near[:32]}
    cache = {}
    for m in MODES:
        seen = set(seeds)
        extra = []
        conflicts = 0
        for i, h, j, k, d in record[m]:
            if not 0 <= i < j < 32:
                raise ValueError("Bad source")
            recipe = (i, h, j, k)
            if recipe not in cache:
                z, c = join(pieces(near[i])[h], pieces(near[j])[k])
                cache[recipe] = contour_key(*z[:2]), score(z), c
            key, v, c = cache[recipe]
            if c != d or key in seen:
                raise ValueError("Repeated contour or changed roles")
            seen.add(key)
            extra.append(v)
            conflicts += int(c > 0)
        if len(extra) > 32:
            raise ValueError("List too long")
        report[m] = {
            **best(whole[: 64 - len(extra)] + extra),
            "added": len(extra),
            "disagree": conflicts,
        }
    if report["distance"]["added"] != report["compatible"]["added"]:
        raise ValueError("Unequal budgets")
    return report


def tables(rows):
    totals = []
    changes = []
    for sub, n in SUBSETS:
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Cohort")
        for key in ("image", "shift"):
            for m in METHODS:
                meta = {"subset": sub, "n": n, "input": key, "method": m}
                totals.append(
                    {
                        **meta,
                        **{
                            k: sum(r[key][m].get(k, 0) for r in group)
                            for k in (*FIELDS, "added", "disagree")
                        },
                    }
                )
                if m in MODES:
                    for k in FIELDS:
                        d = [r[key][m][k] - r[key]["intact"][k] for r in group]
                        changes.append(
                            {
                                **meta,
                                "metric": k,
                                "gain": d.count(1),
                                "loss": d.count(-1),
                                "net": sum(d),
                            }
                        )
    return {"connected_counts.csv": totals, "connected_changes.csv": changes}


def run(paired, refs, root, first, published):
    history = root / "cross_scores"
    src = root / "connected_donors"
    path = root / "connected_scores"
    meta, idx = inputs(src, "all", "generate_connected_donors")
    old, prev = inputs(history, "all", "grade_cycle_amounts")
    if (
        digest(src / "all/done.json") != SEALED
        or digest(history / "all/done.json") != OLD
        or old["refs"] != digest(refs)
        or meta["training"] != config(paired)
        or meta["plan"] != digest(PLAN)
    ):
        raise ValueError("Changed study")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "pred": SEALED,
        "prev": OLD,
        "refs": digest(refs),
        "helpers": signature(
            (
                "paired_program_peers",
                "generate_connected_donors",
                "audit_ordered_instructions",
                "audit_sewn_order",
                "grade_panel_inventory",
                "grade_cycle_options",
                "stitch_topology",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
            )
        ),
    }
    bank = library(paired)
    pieces = make_reader(bank)
    truth = cohort(paired, refs)

    def one(i, name):
        prior = checked(history, prev, i)
        ref = truth[i - 1]
        target = structure(json.loads(ref["geometry_text"]))
        ann = annotated(target, truth=expected(*reference(ref)))
        goals = {s: rings(ann, s) for s in (True, False)}
        result = {}
        j = (i - 2) % 500 + 1
        for key, r in [("image", i), ("shift", j)]:
            result[key] = evaluate(checked(src, idx, r), bank, pieces, target, goals)
        return {
            "input": [prev[name], idx[name], idx[f"case_{j:03d}.json"]],
            "unseen": prior["unseen"],
            "novel": prior["novel"],
            **result,
        }

    if published:
        record, output_idx = inputs(path, "all", Path(__file__).stem)
        # The first published reader shadowed the input index. Allow only
        # that producer or this one, and always recompute every verdict.
        original = "31b0b471568d41008cf18bf3a8f980e2eaac3d6b668885052b55783fc10f0a7d"
        if record.get("code") == original:
            stamp["code"] = original
        if record != stamp:
            raise ValueError("Protocol drift")
        rows = []
        for i in range(1, 501):
            row = one(i, f"case_{i:03d}.json")
            saved = checked(path, output_idx, i)
            if any(saved[k] != v for k, v in row.items()):
                raise ValueError("Verdict drift")
            rows.append(row)
        for k, v in tables(rows).items():
            if (
                render(v) != (path / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced connected proposal recall")
        return
    archive(path, stamp, first, one, tables)
    folder = path / ("first" if first else "all")
    for f in sorted(folder.glob("*.csv")):
        print(f.name, digest(f))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
