"""Replay equality and program projections with global or independent block backtracking."""

import argparse
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from guard_cut_geometry import failures, guarded
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit, restore
from replay_t2_sources import read_inputs
from score_coupled_images import cohort, displacement
from score_stitch_program import checked, matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import endpoint_step, residual
from stitch_topology import decoded
from summarize_visual_mates import interval, write

from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

METHODS = ("equal", "visual_program")
VARIANTS = ("original", "global_guard", "local_guard")
FIELDS = (
    "valid",
    "matched",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "introduced",
    "new_issue",
    "complete",
    "directed",
    "stable_cut",
    "t2",
    "verified",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
)
EFFECTS = (
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "introduced",
    "new_issue",
    "stable_cut",
    "t2",
    "verified",
    "iou_ppm",
    "f1_ppm",
)


def choices(p, ops, initial):
    step = endpoint_step(p, ops)
    return {
        key: guarded(p, ops, key == "local_guard", step=step, initial=initial)
        for key in VARIANTS[1:]
    }


def before_labels(obj, rules):
    p, program, err = parse_output(
        compact({**obj, "relations": rules["visual_program"]}), "program"
    )
    if err or program is None:
        raise ValueError("Missing predicted rules")
    equal = [["seam_equal", *k] for k in sorted(pair(a, b) for _, a, b, *_ in program)]
    initial = failures(p)
    return (
        p,
        initial,
        {
            m: choices(p, ops, initial)
            for m, ops in zip(METHODS, (equal, program), strict=True)
        },
    )


def row_for(i, d, r, record, ref):
    original = record["legal"]["program"]
    if not i == d["rank"] == r["rank"] == record["rank"]:
        raise ValueError("Wrong rank")
    row = {"rank": i, "unseen": record["unseen"], "paths": {}}
    if d["status"] != "ok":
        if any(original[m]["valid"] for m in METHODS):
            raise ValueError("Absent generation")
        for m in METHODS:
            row[m] = {v: dict.fromkeys(FIELDS, 0) for v in VARIANTS}
        return row
    obj = d["geometry"]
    p, initial, candidates = before_labels(obj, r)
    # Both sets of proposals have been fixed. The remaining code only grades them.
    trace = record["paths"][record["paths"]["legal_program_source"]]["trace"]
    gt, truth = reference(ref)
    mapping, _ = intent_transfer(p, gt, truth, matching=panel_iou_cd(p, gt))
    ops = matched_ops(mapping)
    if compact(ops) != compact(trace["oracle"]):
        raise ValueError("Changed initial correspondence")
    before = set(trace["before"])
    complete = int(len(ops) == len(gt.stitches) == len(p.stitches) > 0)
    cache = {}

    def assess(q):
        key = tuple(q.panels[k].vertices.tobytes() for k in p.panels)
        if key in cache:
            return cache[key]
        if displacement(p, q) > 10.00001 or decoded(q) != decoded(p):
            raise ValueError("Invalid motion")
        issues = failures(q)
        bad = {j for j, t in enumerate(ops) if residual(q, t) > 3}
        stats, rematch = audit(q, gt, truth, trace["correspondence"])
        report, _, seen = checked(q, mapping)
        if int(report["summary"]["T1"]["status"] == "fail") != int(bool(issues)):
            raise ValueError("Different cut checks")
        ok = int(complete and not bad)
        stable = int(
            ok
            and stats["post_directed"]
            and stats["same_match"] == len(ops)
            and not issues
        )
        t2 = int(
            bool(ops)
            and seen == {pair(s.a, s.b) for s in p.stitches}
            and t2_from_report(report)
        )
        s = dict(
            valid=1,
            matched=len(ops),
            over=len(bad),
            fixed=len(before - bad),
            harmed=len(bad - before),
            t1_fail=int(bool(issues)),
            introduced=int(bool(issues) and not initial),
            new_issue=int(bool(issues - initial)),
            complete=complete,
            directed=ok,
            stable_cut=stable,
            t2=t2,
            verified=t2 * stable,
            **{k: stats[k] for k in ("iou_ppm", "f1_ppm", "cd_um")},
        )
        evidence = {
            "bad": sorted(bad),
            "post": rematch,
            "vertices": {
                k: v.vertices.tolist()
                for k, v in q.panels.items()
                if not np.array_equal(v.vertices, p.panels[k].vertices)
            },
        }
        cache[key] = s, evidence
        return s, evidence

    for m in METHODS:
        row[m] = {}
        first = restore(obj, trace[m], trace["oracle"])
        for v, (q, levels) in {"original": (first, []), **candidates[m]}.items():
            s, ev = assess(q)
            if v == "original" and any(
                s[k] != original[m][k] for k in s if k in original[m]
            ):
                raise ValueError("Changed source assessment")
            if v != "original" and s["new_issue"]:
                raise ValueError("New cutting issue")
            row[m][v] = s
            row["paths"][m + "_" + v] = dict(levels=levels, **ev)
    return row


def summarize(rows):
    summary = []
    comparisons = []
    contrasts = [
        (a, v, a, b)
        for a in METHODS
        for v, b in (
            ("global_guard", "original"),
            ("local_guard", "original"),
            ("local_guard", "global_guard"),
        )
    ] + [("visual_program", v, "equal", v) for v in VARIANTS]
    for group in ("total", "seen", "unseen"):
        part = [
            r for r in rows if group == "total" or r["unseen"] == int(group == "unseen")
        ]
        n = len(part)
        if not n:
            continue
        for m in METHODS:
            for v in VARIANTS:
                s = {k: sum(r[m][v][k] for r in part) for k in FIELDS}
                for k in ("iou_ppm", "f1_ppm"):
                    s[k] = round(s[k] / n)
                s["cd_um"] = round(s["cd_um"] / s["valid"]) if s["valid"] else ""
                summary.append(dict(support=group, n=n, method=m, mode=v, **s))
        for a, x, b, y in contrasts:
            delta = np.array(
                [
                    [
                        (r[a][x][k] - r[b][y][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in EFFECTS
                    ]
                    for r in part
                ]
            )
            for k, z, (avg, lo, hi) in zip(
                EFFECTS, delta.T, interval(delta), strict=True
            ):
                comparisons.append(
                    {
                        "support": group,
                        "n": n,
                        "method": a,
                        "mode": x,
                        "control": b,
                        "baseline": y,
                        "metric": k,
                        "higher": int((z > 0).sum()),
                        "lower": int((z < 0).sum()),
                        "tied": int((z == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return summary, comparisons


def run(paired, refs, pred, score, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    tables, n = read_inputs("serial", pred, score, first)
    cases = cohort(paired, refs)
    if read(pred / "protocol.json")["paired"] != digest(
        paired / "paired.json"
    ) or n != (8 if first else 500):
        raise ValueError("Wrong validation source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(score / "protocol.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "guard_cut_geometry",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                    "score_stitch_program",
                    "replay_t2_sources",
                    "score_coupled_images",
                    "stitch_topology",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    rows = []
    for i, (d, r) in enumerate(tables["program"][:n], 1):
        dest = out / f"case_{i:03d}.json"
        path = score / dest.name
        if not dest.exists():
            row = row_for(i, d, r, read(path), cases[i - 1])
            row["source"] = digest(path)
            record_json(dest, row)
        row = read(dest)
        if row["rank"] != i or row["source"] != digest(path):
            raise ValueError("Broken resume")
        row.pop("paths")
        rows.append(row)
        if i % 8 == 0:
            print(i, flush=True)
    if n == 500 and sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Wrong support")
    a, b = summarize(rows)
    folder = out / ("first" if first else "all")
    folder.mkdir()
    write(folder / "summary.csv", a)
    write(folder / "contrasts.csv", b)
    print("complete", n, len(a), len(b), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "score", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
