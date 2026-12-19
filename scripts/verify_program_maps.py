"""Check each archived minimizer and re-solve independently of which tied map is visited first."""

import argparse
from pathlib import Path

import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_four_free import block, fetch, sources, validate
from draw_port_stream import checked
from grade_four_free import SOURCES
from plan_conditional_links import private
from predict_stitch_program import digest
from program_relabeling import LEVELS, groups, minimum, named, tables
from relabel_ease import ablate
from relabel_ease import tables as ease_tables
from resolve_program_symmetry import align
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference

from sewable.gen.stitch_program import expand

ARCHIVES = {
    "relabel_grade": "program_relabeling",
    "relabel_exact": "resolve_program_symmetry",
    "ease_bound": "relabel_ease",
}


def verify(ops, req, prev, now):
    if prev["reason"] != now["reason"] or prev.get("edits") != now.get("edits"):
        raise ValueError("Different optimum")
    if "edits" not in prev:
        if prev["reason"] != "graph":
            raise ValueError("Unexpected missing witness")
        return 0
    left = {x[0] for k in ops for x in k}
    right = {x[0] for k in req for x in k}
    ref = groups(req, {k: k for k in right})
    differences = 0
    for level, w, v, cost in zip(
        LEVELS, prev["maps"], now["maps"], prev["edits"], strict=True
    ):
        if set(w) != left or len(w) != len(right) or set(w.values()) != right:
            raise ValueError("Invalid panel bijection")
        blocks = groups(ops, w)
        if (
            blocks.keys() != ref.keys()
            or minimum(ops, req, blocks, ref, w, level) != cost
        ):
            raise ValueError("Invalid assignment witness")
        differences += int(w != v)
    return differences


def audit(src, old, req):
    count = 0
    different = 0
    capped = 0
    draw = src["four_free_draw"]
    for j, p in enumerate(src["edge_budget_plans"]["candidates"]):
        links = [pair(a, b) for a, b, _ in shape(p["actions"])[1]]
        saved = [z["paths"][j] for z in old]
        if len(links) != len(req):
            if any(
                x["reason"] != "count" for r in saved for x in r["methods"].values()
            ):
                raise ValueError("Count mismatch")
            continue
        key = draw["owners"][j]
        raw = (
            draw["entries"][key]
            if key == str(j)
            else block(src["draw"]["drawings"][key])
        )
        validate(raw, p["actions"])
        item = raw["entries"]["separate"]
        codes = expand(item["drawing"]["geometry"], item["rules"])
        ops = named(p, links)
        ops.update(ablate(ops["procedure"], {pair(*o[1:3]): o for o in codes}))
        z = align(links, ops, req)
        for index, a in enumerate(saved):
            if a["limited"]:
                if index or any(
                    x["reason"] != "unresolved" for x in a["methods"].values()
                ):
                    raise ValueError("Unresolved final assignment")
                capped += 1
                continue
            expect = (
                {"separate", "procedure", "equal", "length"}
                if index != 2
                else {"separate", "procedure", "add", "flat"}
            )
            if set(a["methods"]) != expect:
                raise ValueError("Missing policy")
            for m, rec in a["methods"].items():
                different += verify(ops[m], req, rec, z["methods"][m])
                count += len(rec.get("maps", []))
    return count, different, capped


def run(root, paired, refs):
    private(root)
    torch.set_num_threads(1)
    _, files, origin = sources(root, SOURCES)
    archive = {}
    rows = {k: [] for k in ARCHIVES}
    for k, v in ARCHIVES.items():
        z, archive[k] = inputs(root / k, "all", v)
        if not (
            z["origin"] == origin
            and z["refs"] == digest(refs)
            and z["paired"] == digest(paired / "paired.json")
        ):
            raise ValueError("Changed references")
    truth = cohort(paired, refs)
    totals = [0, 0, 0]
    for i in range(1, 501):
        src, sig = fetch(root, files, i)
        req = expected(*reference(truth[i - 1]))
        old = [checked(root / k, archive[k], i) for k in ARCHIVES]
        for k, z in zip(ARCHIVES, old, strict=True):
            if z["input"] != sig or len(z["paths"]) != 4:
                raise ValueError("Changed proposal")
            if k == "ease_bound" and z["ease"] != any(
                v[0] == "ease" for v in req.values()
            ):
                raise ValueError("Incorrect ease stratum")
            rows[k].append(z)
        totals = [x + y for x, y in zip(totals, audit(src, old, req), strict=True)]
    for k, data in rows.items():
        t = ease_tables(data, False) if k == "ease_bound" else tables(data, False)
        for filename, summary in t.items():
            if k == "relabel_exact":
                filename = filename.replace("relabel_", "leaf_")
            if (
                not render(summary)
                == (root / k / "all" / filename).read_bytes()
                == Path("reports", filename).read_bytes()
            ):
                raise ValueError("Publication drift")
    print("verified witnesses, different optimal maps, original caps", *totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
