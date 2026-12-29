"""Explain discordant T2 outcomes without changing the frozen grading rule."""

import argparse
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from score_stitch_program import checked, parse_output

from experiments.structure import grade_relative_drift as grade
from sewable.eval.sewability import t2_from_report
from sewable.gen.stitch_program import compact

draw = grade.draw
judge = grade.judge
STUDY = "relative_drift_sources"
ARCHIVES = {
    "draw_height_programs": draw.ARCHIVE,
    draw.STUDY: "0aad98400caffb031bff70cdcceb45dcd15aeaf8b2030ebdaa3dde0306a3ac9c",
    grade.original.STUDY: grade.BASE,
    grade.STUDY: "4585b0414c6d980e8a915a54814a638913bf99017abba172f2b5276d986028a7",
}
RULES = ("predicted", "equal")
CAUSES = ("matched_only", "default_only", "both", "other")


def cause(matched, unmatched):
    if matched:
        return "both" if unmatched else "matched_only"
    return "default_only" if unmatched else "other"


def check_pair(p, q, g, matched, expected):
    report, valid, seen = checked(q, g)
    if seen != {pair(s.a, s.b) for s in p.stitches} or not matched <= seen:
        raise ValueError("Changed set of graded seams")
    if int(bool(matched) and t2_from_report(report)) != expected["t2"]:
        raise ValueError("Changed T2")
    bad = seen - valid
    if expected["t2"] and bad:
        raise ValueError("Failure on winning side")
    return {
        "matched": len(bad & matched),
        "default": len(bad - matched),
        "unmatched": len(seen - matched),
        "t0_fail": int(report["summary"]["T0"]["status"] == "fail"),
    }


def events(items, sig, ref):
    raw, trials, base, result = items
    if result["input"] != {k: sig[k] for k in list(ARCHIVES)[:-1]}:
        raise ValueError("Wrong scoring parents")
    scores = result["scores"]
    out = {}
    ctx = None
    for m in grade.METHODS:
        values = {k: scores[m + "_" + k] for k in RULES}
        if values["predicted"]["t2"] == values["equal"]["t2"]:
            continue
        if ctx is None:
            owner = raw["owners"]["height"]
            entry = raw["entries"][owner]
            p = parse_output(compact(entry["drawing"]["geometry"]), "geometry")[0]
            tr = judge.as_trace(base["proof"][owner]["initial"])
            ctx = judge.mapping_of(p, ref, tr)
            gt, _, g = ctx
            matched = {pair(*o[1:3]) for o in tr["oracle"]}
        checks = {}
        for k, v in values.items():
            if v["matched"] != len(matched) or v["complete"] != int(
                len(matched) == len(gt.stitches) == len(p.stitches) > 0
            ):
                raise ValueError("Different coverage")
            if m != "archive" and result["states"][m + "_" + k] == "accepted":
                q = draw.restore(p, trials["trials"][k][m]["solution"])
            else:
                q = draw.restore(p, **entry["solutions"][draw.policy(k)]["step"])
            checks[k] = check_pair(p, q, g, matched, v)
        win, lose = sorted(RULES, key=lambda k: -values[k]["t2"])
        z = checks[lose]
        out[m] = {
            "winner": win,
            "complete": values[win]["complete"],
            "verified": values[win]["verified"],
            "joint": values[win]["joint"],
            "cause": cause(z["matched"], z["default"]),
            "target_missing": len(gt.stitches) - len(matched),
            **z,
        }
    return {"events": out}


def tables(rows):
    data = []
    for m in grade.METHODS:
        for win in RULES:
            for complete in (1, 0):
                seq = [
                    v
                    for r in rows
                    if (v := r["events"].get(m))
                    and v["winner"] == win
                    and v["complete"] == complete
                ]
                counts = Counter(v["cause"] for v in seq)
                data.append(
                    {
                        "method": m,
                        "winner": win,
                        "complete": complete,
                        "n": len(seq),
                        **{j: counts[j] for j in CAUSES},
                        **{
                            j: sum(x[j] for x in seq)
                            for j in (
                                "matched",
                                "default",
                                "unmatched",
                                "target_missing",
                                "verified",
                                "joint",
                                "t0_fail",
                            )
                        },
                    }
                )
    return {"relative_drift_sources.csv": data}


def run(root, paired, refs, full, published):
    a = read(root / grade.STUDY / "protocol.json")
    if (
        a["refs"] != digest(refs)
        or a["paired"] != digest(paired / "paired.json")
        or a["code"] != digest(Path(grade.__file__))
    ):
        raise ValueError("Different source")
    tag = {
        "archives": ARCHIVES,
        "refs": a["refs"],
        "paired": a["paired"],
        "code": digest(Path(__file__)),
        "checks": [
            digest(p)
            for p in map(
                Path,
                (
                    "scripts/score_stitch_program.py",
                    "scripts/run_free_boundary.py",
                    "sewable/eval/sewability.py",
                    "scripts/trace_sparse_repairs.py",
                ),
            )
        ],
    }
    if full:
        draw.draw.old.base.check(root / STUDY, "first")
    pop = draw.draw.old.cohort(paired, refs)
    draw.draw.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: events(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        p.add_argument(key, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
