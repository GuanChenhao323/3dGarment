"""Evaluate first coordinates and pre-projection drawings from the sealed role experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from draw_role_amount import EARLY
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import checked as check
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

STAGES = ("first", "free", *EARLY)
FIELDS = (
    "valid",
    "matched",
    "complete",
    "over",
    "t1_fail",
    "t2",
    "spr",
    "verified",
    "iou_ppm",
    "f1_ppm",
)


def evaluate(d, gt, truth):
    if d["status"] != "ok":
        return dict.fromkeys(FIELDS, 0)
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    match = panel_iou_cd(p, gt)
    f = stitch_f1(p, gt, matching=match)
    g, info = intent_transfer(p, gt, truth, matching=match)
    ops = matched_ops(g)
    if info["n_declared"] or not len(ops) == info["n_gt_match"] <= f["tp"]:
        raise ValueError("Wrong transfer")
    report, _, seen = check(p, g)
    t1 = int(report["summary"]["T1"]["status"] == "fail")
    t2 = int(
        bool(ops)
        and seen == {pair(s.a, s.b) for s in p.stitches}
        and t2_from_report(report)
    )
    complete = int(0 < len(ops) == len(gt.stitches) == len(p.stitches))
    over = sum(residual(p, t) > 3 for t in ops)
    return {
        "valid": 1,
        "matched": len(ops),
        "complete": complete,
        "over": over,
        "t1_fail": t1,
        "t2": t2,
        "spr": t2 * (1 - t1),
        "verified": int(complete and not over and t2 and not t1),
        "iou_ppm": round(1e6 * match["iou_mean"]),
        "f1_ppm": round(1e6 * f["f1"]),
    }


def assess(job):
    e, i, ref, stamp, h = job
    truth = reference(ref)
    if e["status"] == "ok":
        records = {"first": e["raw"], **e["drafts"]}
        results = {k: evaluate(d, *truth) for k, d in records.items()}
        for k, owner in e["owners"].items():
            results[k] = results[owner]
    else:
        results = {k: dict.fromkeys(FIELDS, 0) for k in STAGES}
    return {
        "rank": i,
        "source": stamp,
        "input": h,
        "design": ref["design_id"],
        "before": results,
    }


def run(paired, refs, draw, out, first, workers):
    meta = read(draw / "protocol.json")
    src = read(draw / "all/done.json")
    if not (
        1 <= workers <= 2
        and out.resolve().is_relative_to(Path.home().resolve())
        and meta["paired"] == digest(paired / "paired.json")
        and meta["code"] == digest(Path(__file__).with_name("draw_role_amount.py"))
        and meta["helpers"] == signature(meta["helpers"])
        and src["source"] == digest(draw / "protocol.json")
    ):
        raise ValueError("Different archive")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(draw / "all/done.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "score_coupled_images",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                )
            ),
            "checker": [
                digest(Path(f))
                for f in (
                    "sewable/eval/metrics.py",
                    "sewable/eval/sewability.py",
                    "sewable/check/t2_seams.py",
                )
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    jobs = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        row = checked(draw, src["files"], i)
        if not first and i <= SIZE + 8:
            old = checked(out, pilot["files"], i)
            if old["input"] != src["files"][name]:
                raise ValueError("Wrong pilot inputs")
            files[name] = pilot["files"][name]
        else:
            jobs.append((row["entry"], i, cases[i - 1], stamp, src["files"][name]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for v in pool.map(assess, jobs):
            name = f"case_{v['rank']:03d}.json"
            record_json(out / name, v)
            files[name] = digest(out / name)
            if v["rank"] % 8 == 0:
                print(v["rank"], flush=True)
    if len(files) != (8 if first else 500 - SIZE):
        raise ValueError("Dropped inputs")
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
