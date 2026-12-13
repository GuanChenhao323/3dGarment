"""Apply the independent checker to pre-solve drawings and pair with projected outcomes."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import checked as check
from score_stitch_program import matched_ops, parse_output, reference
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import interval
from verify_part_aux import SLOTS

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact


def raw(d, gt, truth):
    if d["status"] != "ok":
        if d["status"] not in ("generation_rejected", "limit", "overflow"):
            raise ValueError("Unknown rejection")
        return dict.fromkeys(
            (
                "valid",
                "matched",
                "over",
                "complete",
                "clean",
                "cut_fail",
                "t2",
                "verified",
                "iou_ppm",
                "f1_ppm",
            ),
            0,
        )
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    shape = panel_iou_cd(p, gt)
    f = stitch_f1(p, gt, matching=shape)
    graph, info = intent_transfer(p, gt, truth, matching=shape)
    ops = matched_ops(graph)
    if info["n_declared"] or not len(ops) == info["n_gt_match"] <= f["tp"]:
        raise ValueError("Changed assignment")
    complete = int(len(ops) == len(p.stitches) == len(gt.stitches) > 0)
    report, _, seen = check(p, graph)
    cut = int(report["summary"]["T1"]["status"] == "fail")
    t2 = int(
        bool(ops)
        and seen == {pair(s.a, s.b) for s in p.stitches}
        and t2_from_report(report)
    )
    over = len(compare(p, ops))
    clean = int(complete and not cut and not over)
    return {
        "valid": 1,
        "matched": len(ops),
        "over": over,
        "complete": complete,
        "clean": clean,
        "cut_fail": cut,
        "t2": t2,
        "verified": t2 * clean,
        "iou_ppm": round(1e6 * shape["iou_mean"]),
        "f1_ppm": round(1e6 * f["f1"]),
    }


def summarize(rows):
    table = []
    pairs = []
    for tag, g in groups(rows):
        for slot, m in SLOTS.items():
            v = [r[slot] for r in g]
            total = {k: sum(r[k] for r in v) for k in v[0]}
            for k in ("iou_ppm", "f1_ppm"):
                total[k] = round(total[k] / len(g))
            table.append({"n": len(g), "support": tag, "method": m, **total})
            for rule in ("equal", "program_fixed", "independent"):
                keys = ("t2", "verified", "iou_ppm", "f1_ppm")
                diff = np.array(
                    [[r["post"][slot][rule][k] - r[slot][k] for k in keys] for r in g],
                    float,
                )
                diff[:, 2:] /= 1e6
                for k, col, ci in zip(keys, diff.T, interval(diff), strict=True):
                    pairs.append({**effect(tag, m, "raw", k, col, ci), "policy": rule})
    return {"summary.csv": table, "pairs.csv": pairs}


def reconcile(r, post):
    if post["input"] != r["input"] or post["rank"] != r["rank"]:
        raise ValueError("Wrong grade")
    for k in SLOTS:
        if any(
            post["scores"][k]["raw"][q] != r[k][q] for q in post["scores"][k]["raw"]
        ):
            raise ValueError("Changed raw replay")
    r.update(post=post["scores"], unseen=post["unseen"])


def run(paired, refs, base, draw, grade, out, first, collect):
    n = 8 if first else 500
    part = "first" if first else "all"
    dm, df = inputs(draw, part, "verify_part_aux")
    _, bf = prior(base)
    if (
        dm["paired"] != digest(paired / "paired.json")
        or dm["base"] != digest(base / "all/done.json")
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Wrong archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "compare_vertex_transfer",
                    "verify_part_aux",
                    "score_stitch_program",
                    "score_stitch_vertex",
                    "score_coupled_images",
                    "compare_visible_repairs",
                    "summarize_visual_mates",
                    "score_joint_runs",
                    "draw_port_stream",
                )
            ),
            "draw": digest(draw / "protocol.json"),
            "refs": digest(refs),
            "base": dm["base"],
        },
    )
    stamp = digest(out / "protocol.json")
    if collect:
        gm, gf = inputs(grade, part, "verify_part_aux")
        cache = read(out / (part + "_raw") / "done.json")
        if (
            cache["source"] != stamp
            or gm["input"] != digest(draw / "protocol.json")
            or gm["refs"] != digest(refs)
        ):
            raise ValueError("Wrong grade")
        record_json(
            out / ("input_" + part + ".json"),
            {"source": stamp, "input": digest(grade / part / "done.json")},
        )
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        dst = out / f"case_{i:03d}.json"
        if collect:
            row = checked(out, cache["files"], i)
            reconcile(row, checked(grade, gf, i))
            rows.append(row)
        else:
            rec = checked(draw, df, i)
            if rec["old"] != bf[dst.name]:
                raise ValueError("Wrong control")
            row = {"rank": i, "source": stamp, "input": df[dst.name]}
            gt, truth = reference(ref)
            original = checked(base, bf, i)["independent"]["drawing"]
            for slot in SLOTS:
                key = rec["use"][slot]
                if key == slot:
                    row[slot] = raw(
                        original if key == "prefix" else rec["entries"][key]["drawing"],
                        gt,
                        truth,
                    )
                else:
                    row[slot] = row[key]
            record_json(dst, row)
        files[dst.name] = digest(dst)
        if i % 100 == 0:
            print(i, flush=True)
    finish(
        out,
        part if collect else part + "_raw",
        files,
        summarize(rows) if collect else None,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--collect", action="store_true")
    run(**vars(ap.parse_args()))
