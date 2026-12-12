"""Replay one image-program proposal under three line searches, without fitting a new network."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from guard_cut_geometry import failures, guarded
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output, reference
from solve_local_seam_graph import endpoint_step, residual, solve_local
from stitch_topology import decoded
from summarize_visual_mates import write

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.gen.stitch_program import compact

MODES = ("original", "global_guard", "local_guard")
FIELDS = (
    "valid",
    "t1_fail",
    "introduced",
    "new_issue",
    "complete",
    "directed",
    "cut_directed",
    "exact_cut_directed",
    "matched",
    "before",
    "over",
    "fixed",
    "harmed",
    "moved",
    "changed",
    "motion_um",
    "iou",
    "f1",
    "cd_mm",
)


def assess(i, r, prop, original, ref):
    by = {x["method"]: x for x in original["rows"]}
    raw, base = by["raw"], by["visual_program"]
    if r["rank"] != i or prop["rank"] != i or base["rank"] != i:
        raise ValueError("Rank changed")
    rows = {
        m: {
            "rank": i,
            "method": m,
            "status": base["status"],
            **dict.fromkeys(FIELDS, 0),
        }
        for m in MODES
    }
    evidence = {}
    if base["status"] not in ("ok", "no_match"):
        for a in rows.values():
            a["cd_mm"] = None
        return list(rows.values()), evidence
    p, ops, reason = parse_output(
        compact({**r["geometry"], "relations": prop["visual_program"]}), "program"
    )
    if reason or ops is None:
        raise ValueError("Missing rules")
    step = endpoint_step(p, ops)
    initial = failures(p)
    if int(bool(initial)) != raw["t1_fail"]:
        raise ValueError("Changed T1 baseline")
    candidates = {"original": (solve_local(p, ops), [])}
    for m in MODES[1:]:
        candidates[m] = guarded(p, ops, m == "local_guard", step=step, initial=initial)
    # All decisions are now fixed. Only the evaluation below reads the reference.
    trace = original["trace"]
    oracle = trace["oracle"]
    prev = set(trace["before"])
    gt = None

    def signature(q):
        return tuple(q.panels[k].vertices.tobytes() for k in p.panels)

    origin = signature(candidates["original"][0])
    cache = {signature(p): [raw[k] for k in ("iou", "f1", "cd_mm")]}
    for m, (q, levels) in candidates.items():
        key = signature(q)
        vertices = {
            k: v.vertices.tolist()
            for k, v in q.panels.items()
            if not np.array_equal(v.vertices, p.panels[k].vertices)
        }
        motion = max(
            float(np.abs(v.vertices - p.panels[k].vertices).sum(1).max())
            for k, v in q.panels.items()
        )
        if decoded(q) != decoded(p) or motion > 10.00001:
            raise ValueError("Motion or topology violation")
        issues = failures(q) if motion else initial
        added = issues - initial
        bad = {j for j, op in enumerate(oracle) if residual(q, op) > 3}
        if not set(trace["blocked"]) <= bad:
            raise ValueError("Infeasible seam solved")
        if m == "original":
            stored = trace["visual_program"]
            if (
                stored["vertices"] != vertices
                or stored["bad"] != sorted(bad)
                or base["t1_fail"] != bool(issues)
            ):
                raise ValueError("Original did not replay")
            cache[key] = [base[k] for k in ("iou", "f1", "cd_mm")]
        elif added:
            raise ValueError("New cutting issue")
        if key not in cache:
            if gt is None:
                gt = reference(ref)[0]
            shape = panel_iou_cd(q, gt)
            cache[key] = [
                shape["iou_mean"],
                stitch_f1(q, gt, matching=shape)["f1"],
                shape["cd_mm_mean"],
            ]
        iou, f1, cd = cache[key]
        good = bool(base["complete"] and not bad)
        rows[m].update(
            valid=1,
            t1_fail=int(bool(issues)),
            introduced=int(bool(issues) and not initial),
            new_issue=int(bool(added)),
            complete=base["complete"],
            directed=int(good),
            cut_directed=int(good and not issues),
            exact_cut_directed=int(good and not issues and base["exact"]),
            matched=len(oracle),
            before=len(prev),
            over=len(bad),
            fixed=len(prev - bad),
            harmed=len(bad - prev),
            moved=int(motion > 1e-7),
            changed=int(key != origin),
            motion_um=round(1000 * motion),
            iou=iou,
            f1=f1,
            cd_mm=cd,
        )
        evidence[m] = {
            "levels": levels,
            "vertices": vertices,
            "bad": sorted(bad),
            "added": [list(t) for t in added],
        }
    return list(rows.values()), evidence


def run(paired, refs, contours, rules, scores, out, pilot):
    cfg = read(paired / "paired.json")
    info = read(scores / "protocol.json")
    val = paired / "geometry.val.jsonl"
    if (
        info["pilot"] != pilot
        or info["paired"] != digest(paired / "paired.json")
        or info["rules"] != digest(rules / "protocol.json")
        or read(rules / "protocol.json")["drawing"]
        != digest(contours / "protocol.json")
        or read(contours / "protocol.json")["predictions"]
        != digest(contours / "predictions.json")
        or digest(rules / "rules.json") != read(rules / "protocol.json")["rules"]
        or digest(val) != cfg["val"]["geometry"]["sha256"]
        or digest(refs) != cfg["val"]["source_sha256"]
        or any(digest(Path(k)) != v for k, v in info["scripts"].items())
    ):
        raise ValueError("Protocol mismatch")
    n = 32 if pilot else 500
    cases = list(islice(records(val), n))
    wanted = {x["garment_id"] for x in cases}
    source = {r["garment_id"]: r for r in records(refs) if r["garment_id"] in wanted}
    if len(source) != n:
        raise ValueError("Missing reference")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "pilot": pilot,
            "source": digest(scores / "protocol.json"),
            "code": digest(Path(__file__)),
            "guard": digest(Path(__file__).with_name("guard_cut_geometry.py")),
        },
    )
    rows = []
    for i, (case, drawing, rule) in enumerate(
        zip(
            cases,
            read(contours / "predictions.json"),
            read(rules / "rules.json"),
            strict=True,
        ),
        1,
    ):
        ref = source[case["garment_id"]]
        if ref["split"] != "val" or any(
            case[k] != ref[k] for k in ("images", "design_id", "split")
        ):
            raise ValueError("Mismatched target")
        path = out / f"case_{i:03d}.json"
        src = scores / path.name
        if not src.is_file():
            print("Waiting for original case", i, flush=True)
            return
        if not path.exists():
            group, trace = assess(i, drawing, rule, read(src), ref)
            record_json(path, {"source": digest(src), "rows": group, "trace": trace})
        saved = read(path)
        if saved["source"] != digest(src) or [
            (r["rank"], r["method"]) for r in saved["rows"]
        ] != [(i, m) for m in MODES]:
            raise ValueError("Changed source")
        rows.extend(saved["rows"])
        if i % 50 == 0:
            print(i, flush=True)
    write(out / "scores.csv", rows)
    print("complete", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "refs", "contours", "rules", "scores", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
