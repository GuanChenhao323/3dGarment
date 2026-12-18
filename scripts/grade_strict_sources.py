"""Rematch selected direct proposals, reusing exact Raw and Direct evaluations."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from close_program_balance import restore
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from draw_strict_sources import PLAN, SELECTORS, SOURCES, declarations, satisfies
from grade_direct_balance import DIRECT, measure
from grade_program_peers import study
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from score_program_balance import GRADED, grade
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from strict_source_tables import KEYS, tables
from trace_balance_closure import SCORED

DRAWN = "e89e943dd010c825e8ba90724fb4f1eed3ed87c68bd70f4dbb1f3321faa53465"
FALLBACK = "1d698ab66e55383999829ce91b27cbb1a0794b97357e1eeff45185f1f2fe6f9c"


def assemble(text, target, old, pred, items, base, prior):
    results = {k: {} for k in SELECTORS}
    proof = {}
    if not pred["choices"]:
        if not old["stats"]["raw"]["generation_rejected"] or items:
            raise ValueError("Changed rejection")
        for k in SELECTORS:
            for m in SOURCES:
                results[k][m] = {**dict.fromkeys(KEYS, 0), "rejected": 1}
        return {"scores": results, "new_matches": proof}
    p, ops, err = parse_output(text, "program")
    terms = expected(*target)
    stitches = json.loads(text)["stitches"]
    initial = old["proofs"]["raw"]["links"]
    cache = {
        "raw": (old["stats"]["raw"], initial),
        "emitted": (old["stats"]["direct"], old["proofs"]["direct"]["links"]),
    }
    for m in SOURCES:
        z = pred["choices"][m]
        rules = declarations(items, m)
        if satisfies(p, rules) != z["before"]:
            raise ValueError("Changed original")
        for k in SELECTORS:
            owner = z["owner"] if z[k] else "raw"
            if owner not in cache:
                d = pred["drawings"][owner]
                q = restore(p, d["vertices"])
                s = {
                    "motion_um": round(1000 * d["motion"]),
                    "past_ten": int(d["motion"] > 10.00001),
                }
                aligned = {
                    **base,
                    "items": [
                        {**v, "scores": measure(v, items[v["key"]])["scores"]}
                        for v in base["items"]
                    ],
                }
                report = grade(
                    q, owner, target, terms, stitches, ops, initial, aligned, s
                )
                proof[owner] = report
                cache[owner] = (s, report["links"])
            s, links = cache[owner]
            if z[k] and (
                s["cut"]
                or s["own"] != z["common_after"]
                or (k == "own" and not z["after"])
                or (k == "common" and not s["own"])
            ):
                raise ValueError("Invalid replacement")
            valid = score(terms, stitches, rules, links)["all"]["full_rule"]
            own = z["after"] if z[k] else z["before"]
            source_joint = s["clean"] * valid * own
            row = {
                f: s[f]
                for f in (
                    "past_ten",
                    "motion_um",
                    "clean",
                    "cut",
                    "t2",
                    "iou_ppm",
                    "f1_ppm",
                    "matched",
                    "hit",
                )
            }
            row.update(
                swaps=z[k],
                rejected=0,
                source_joint=source_joint,
                common_joint=s["joint"],
                joint=source_joint if k == "own" else s["joint"],
            )
            if m == "emitted":
                if row["common_joint"] != source_joint or any(
                    v != prior[f]
                    for f, v in row.items()
                    if f not in ("rejected", "common_joint", "source_joint")
                ):
                    raise ValueError("Failed per-design Direct replay")
            results[k][m] = row
    return {"scores": results, "new_matches": proof}


def run(val, refs, draw, lookup, root, first, published):
    b = root / "edge_balance"
    c = b / "closure"
    src = b / "strict_sources"
    last = c / "fallback/grade"
    cases, texts, df, lf = study(val, refs, draw, lookup)
    meta, di = inputs(src, "all", "draw_strict_sources")
    old, gi = inputs(c / "grade", "all", "score_program_balance")
    _, fi = inputs(last, "all", "grade_closure_fallback")
    _, mi = inputs(b / "direct", "all", "direct_balance_controls")
    _, bi = inputs(b / "grade", "all", "grade_edge_balance")
    locks = [DRAWN, SCORED, FALLBACK, DIRECT, GRADED]
    if (
        [
            digest(d / "all/done.json")
            for d in (src, c / "grade", last, b / "direct", b / "grade")
        ]
        != locks
        or digest(PLAN) != meta["plan"]
        or digest(refs) != old["refs"]
    ):
        raise ValueError("Incompatible inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "locks": locks,
        "plan": meta["plan"],
        "helpers": {
            **meta["helpers"],
            **old["helpers"],
            **signature(
                ("score_program_balance", "draw_strict_sources", "strict_source_tables")
            ),
        },
    }
    out = src / "grade"
    if published:
        prev, ff = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, ff, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed table")
        print("Verified direct source comparisons")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        pred = checked(src, di, i)
        report = checked(c / "grade", gi, i)
        prior = checked(last, fi, i)
        assignments = checked(b / "direct", mi, i)
        base = checked(b / "grade", bi, i)
        if (
            report["input"] != [df[name], lf[name], pred["input"][0], bi[name]]
            or prior["input"] != [pred["input"][1], gi[name]]
            or pred["input"][2] != mi[name]
            or assignments["input"][:2] != [df[name], pred["input"][3]]
        ):
            raise ValueError("Unpaired score")
        target = reference(targets[cases[i - 1]["garment_id"]])
        return {
            "input": [idx[name] for idx in (di, gi, fi, mi, bi)],
            **assemble(
                texts[i - 1],
                target,
                report,
                pred,
                assignments["items"],
                base,
                prior["arms"]["strict"]["direct"],
            ),
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
