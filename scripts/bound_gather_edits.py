"""Localize failures to single and repeated predicted gather interfaces."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from bound_monotone_gathers import MIN, SEAL, intervals
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from project_stitch_addresses import answers
from seam_fragments import signature
from stitch_topology import structure

PLAN = Path("docs/gather-edit-support.md")
OLD = "977a7ab04790c722d10bf15cd2a941f8eb98df3db23e40e852aa12e7e7c975c0"
CATEGORIES = ("ineligible", "passed", "single", "multi", "either", "both", "impossible")


def costs(a, mate):
    requirements = defaultdict(list)
    for r in a:
        if r["kind"] == "ease":
            if not r["original"]:
                return None
            continue
        u = tuple(r["u"])
        requirements[u[0], mate[u][0]].append(r)
    count = Counter()
    for items in requirements.values():
        key = "single" if len(items) == 1 else "multi"
        count[key] += 1
        need = not all(r["original"] for r in items)
        distinct = len({r["amount"] for r in items}) > 1
        iv = intervals(items, "generated", "fixed")
        feasible = max((lo for x, lo, hi in iv), default=MIN) <= min(
            (hi for x, lo, hi in iv), default=MIN
        )
        count["bad_" + key] += int(need)
        count["changed"] += int(need or distinct)
        count["blocking"] += int(need and not feasible)
        count["conflict"] += int(not feasible)
        count["distinct"] += int(distinct)
    return dict(count)


def classify(items):
    if not items:
        return {"category": "ineligible"}
    if (
        len(
            {
                (d.get("single", 0), d.get("multi", 0), d.get("distinct", 0))
                for d in items
            }
        )
        != 1
    ):
        raise ValueError("Different groups")
    costs = [Counter(d) for d in items]
    edits = [x for x in costs if not x["blocking"]]
    tied = [x for x in costs if not x["conflict"]]
    ns = min((x["bad_single"] + x["bad_multi"] for x in edits), default=None)
    single = any(not x["bad_multi"] for x in edits)
    multi = any(not x["bad_single"] for x in edits)
    label = (
        "passed"
        if ns == 0
        else "impossible"
        if ns is None
        else "either"
        if single and multi
        else "single"
        if single
        else "multi"
        if multi
        else "both"
    )
    return {
        "category": label,
        "errors": ns,
        "tied_edits": min((x["changed"] for x in tied), default=None),
        "single": costs[0]["single"],
        "multi": costs[0]["multi"],
        "distinct": costs[0]["distinct"],
        "possible": int(bool(tied)),
        "replace_repeats": int(any(not x["bad_single"] for x in tied)),
    }


def tables(rows):
    totals = []
    for s, n in (("overall", 500), ("nonmodal", 303), ("other", 197)):
        g = [
            r["result"]
            for r in rows
            if s == "overall" or r["nonmodal"] == (s == "nonmodal")
        ]
        c = Counter(r["category"] for r in g)
        if len(g) != n or sum(c[k] for k in CATEGORIES) != n:
            raise ValueError("Different subset")
        eligible = [r for r in g if r["category"] != "ineligible"]
        totals.append(
            {
                "subset": s,
                "n": n,
                **{k: c[k] for k in CATEGORIES},
                "one": sum(r["errors"] == 1 for r in eligible),
                "several": sum((r["errors"] or 0) >= 2 for r in eligible),
                "has_multi": sum(r["multi"] > 0 for r in eligible),
                "repeated": sum(r["multi"] for r in eligible),
                "singletons": sum(r["single"] for r in eligible),
                "unequal": sum(r["distinct"] for r in eligible),
                "forced": sum(r["replace_repeats"] for r in eligible),
                "all_tied": sum(r["possible"] for r in eligible),
                "single_edits_with_tie": sum(
                    r["tied_edits"] == 1 and r["errors"] != 0 for r in eligible
                ),
            }
        )
    return {"groupedit_support.csv": totals}


def run(val, root, first, published):
    path = root / "gather_witnesses"
    prior = root / "gather_ties"
    out = root / "group_edit"
    meta, wi = inputs(path, "all", "enumerate_gather_witnesses")
    _, pi = inputs(prior, "all", "bound_gather_ties")
    _, texts, seal = answers(val.parent / "paired", val, False)
    if (
        seal != DEVELOPMENT
        or digest(path / "all/done.json") != SEAL
        or digest(prior / "all/done.json") != OLD
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "maps": SEAL,
        "prev": OLD,
        "seal": seal,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "bound_default_gather",
                    "bound_monotone_gathers",
                    "enumerate_gather_witnesses",
                    "project_stitch_addresses",
                    "stitch_topology",
                )
            ),
        },
    }

    def sig(name):
        return [wi[name], pi[name]]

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
        print("Reproduced group edit opportunity")
        return

    def one(i, name):
        row = checked(path, wi, i)
        prev = checked(prior, pi, i)

        if prev["input"][0] != wi[name]:
            raise ValueError("Different witness")
        assignments = row["maps"].get("shape", [])
        links = (
            structure(json.loads(texts["geometry"][i - 1]))[1] if assignments else []
        )
        mate = {u: v for a, b, _ in links for u, v in ((a, b), (b, a))}
        items = [r for a in assignments if (r := costs(a, mate)) is not None]
        result = classify(items)
        if (
            (result["category"] == "passed") != (row["old"]["shape"] == 7)
            or bool(result.get("possible")) != (prev["values"]["pair"] is not None)
            or result.get("single", 0) + result.get("multi", 0)
            != prev["groups"].get("pair", 0)
        ):
            raise ValueError("Changed verdict")
        return {
            "input": sig(name),
            "nonmodal": row["nonmodal"],
            "result": result,
            "costs": items,
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
