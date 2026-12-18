"""Recompute geometry and independent stitch checks after simultaneous panel closure."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from close_program_balance import PLAN, restore
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_program_peers import LOOK, study
from paired_controls import references
from paired_program_peers import archive
from predict_edge_balance import METHODS
from predict_stitch_program import digest
from program_balance_tables import FIELDS, tables
from rematch_coupled_images import changes
from score_rule_recovery import expected, score
from score_stitch_program import checked as verify
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.check.seamline import seam_line_residual
from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

SEALED = "a3924276bb8af1ab95c3875fd38466eaa35865b355272ff209f03c10c62dc391"
GRADED = "f2914c6e66c0c2320b425645574085c8d96e5e66be91fa7a33c8c03e1bcec9dd"


def fixed(q, items, m):
    old = set()
    now = set()
    for v in items:
        k = v["key"]
        a, b = [q.edge(tuple(r)).length() for r in json.loads(k)]
        if v["flip"]:
            a, b = b, a
        if v["scores"][m]["hit"]:
            old.add(k)
        if seam_line_residual(v["kind"], a, b, v["value"]) <= 3:
            now.add(k)
    return now, old


def grade(q, m, target, terms, stitches, ops, initial, base, s):
    gt, graph = target
    shape = panel_iou_cd(q, gt)
    f1 = stitch_f1(q, gt, matching=shape)["f1"]
    mapping, info = intent_transfer(q, gt, graph, matching=shape)
    links = info["per_stitch"]
    oracle = matched_ops(mapping)
    if (
        info["n_declared"]
        or info["n_gt_match"] != len(oracle)
        or (m == "raw" and links != initial)
    ):
        raise ValueError("Changed correspondence")
    scores = score(terms, stitches, ops, links)["all"]
    complete = scores["complete"]
    if scores["match"] != len(oracle):
        raise ValueError("Incorrect matched count")
    seen, offered = fixed(q, base["items"], m)
    valid = {compact(pair(*x[1:3])) for x in oracle if residual(q, x) <= 3}
    if m == "raw" and not (valid == seen == offered):
        raise ValueError("Filed hit mismatch")
    report, _, traced = verify(q, mapping)
    t2 = int(
        bool(oracle)
        and {pair(*x[1:3]) for x in ops} == traced
        and t2_from_report(report)
    )
    cut = int(report["summary"]["T1"]["status"] == "fail")
    full = int(complete and len(valid) == len(oracle))
    clean = full * t2 * (1 - cut)
    own = int(bool(ops) and all(residual(q, x) <= 3 for x in ops))
    moves = changes(initial, links)
    s.update(
        ok=1,
        fixed=int(base["complete"] and len(seen) == len(base["items"])),
        fixed_hit=len(seen),
        fixed_gain=len(seen - offered),
        fixed_loss=len(offered - seen),
        matched=len(oracle),
        hit=len(valid),
        complete=complete,
        full=full,
        t2=t2,
        cut=cut,
        clean=clean,
        instructions=scores["full_rule"],
        own=own,
        joint=own * scores["full_rule"] * clean,
        iou_ppm=round(1e6 * shape["iou_mean"]),
        f1_ppm=round(1e6 * f1),
        **{k: moves[k] for k in ("reassigned", "lost", "gained")},
    )
    return {
        "links": links,
        "valid": sorted(valid),
        "fixed": sorted(seen),
        "failed": [
            r["check"]
            for r in report["items"]
            if r["status"] == "fail" and r["level"] in ("T0", "T1", "T2")
        ],
    }


def evaluate_row(text, target, old, d, base):
    stats = {m: dict.fromkeys(FIELDS, 0) for m in METHODS}
    proofs = {}
    if not d["drawings"]:
        if not base["rejected"]:
            raise ValueError("Lost prediction")
        for s in stats.values():
            s["generation_rejected"] = 1
        return {"stats": stats, "proofs": proofs}
    origin, ops, _ = parse_output(text, "program")
    stitches = json.loads(text)["stitches"]
    terms = expected(*target)
    initial = old["proof"]["program"]["initial"]
    for m, s in stats.items():
        v = d["drawings"][m]
        count = sum(x["scores"][m]["hit"] for x in base["items"])
        s.update(
            sample_hit=count,
            sample=int(base["complete"] and count == len(base["items"])),
        )
        if v["status"] == "rejected":
            s["construction_failed"] = 1
            s["fixed_loss"] = count
            continue
        s.update(
            motion_um=round(1000 * v["motion"]),
            past_ten=int(v["motion"] > 10.00001),
            halved=int(v["halves"] > 0),
        )
        q = origin if m == "raw" else restore(origin, v["vertices"])
        proofs[m] = grade(q, m, target, terms, stitches, ops, initial, base, s)
    return {"stats": stats, "proofs": proofs}


def run(val, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(val, refs, draw, lookup)
    b = root / "edge_balance"
    src = b / "closure"
    meta, idx = inputs(src, "all", "close_program_balance")
    _, f = inputs(b / "grade", "all", "grade_edge_balance")
    if (
        digest(src / "all/done.json") != SEALED
        or digest(b / "grade/all/done.json") != GRADED
        or digest(PLAN) != meta["plan"]
    ):
        raise ValueError("Changed geometry")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "pred": SEALED,
        "lookup": LOOK,
        "lengths": GRADED,
        "refs": digest(refs),
        "plan": meta["plan"],
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "close_program_balance",
                    "program_balance_tables",
                    "rematch_coupled_images",
                    "grade_program_peers",
                    "paired_controls",
                    "score_rule_recovery",
                    "solve_local_seam_graph",
                )
            ),
        },
        "metrics": digest(Path("sewable/eval/metrics.py")),
        "transfer": digest(Path("sewable/eval/sewability.py")),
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
            raise ValueError("Changed evaluation")
        print("Verified program balance closure")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        d = checked(src, idx, i)
        base = checked(b / "grade", f, i)
        old = checked(lookup, lf, i)
        if base["input"] != [df[name], lf[name], d["input"]]:
            raise ValueError("Different sequence")
        target = reference(targets[cases[i - 1]["garment_id"]])
        return {
            "input": [df[name], lf[name], idx[name], f[name]],
            **evaluate_row(texts[i - 1], target, old, d, base),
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
