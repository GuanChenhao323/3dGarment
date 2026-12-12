"""Paired variants of shared length decoding with unstitched straight edges and margin controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from free_boundary_lengths import decode, restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import sources
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement
from score_stitch_program import checked, matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import MODES, control, groups, plans
from summarize_visual_mates import interval, write

from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

VARIANTS = {
    **{m: (m, True, False) for m in MODES},
    "fixed_again": ("visual_program", False, False),
    "tight_fixed": ("visual_program", False, True),
    "tight_free": ("visual_program", True, True),
}
ARMS = (*VARIANTS, "archive")
PAIRS = [
    ("visual_program", m)
    for m in ("equal", "visual_geometry", "declared", "fixed_again", "archive")
] + [
    ("tight_fixed", "fixed_again"),
    ("tight_free", "visual_program"),
    ("fixed_again", "archive"),
]
KEYS = (
    "valid",
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "complete",
    "matched",
    "over",
    "fixed",
    "harmed",
    "directed",
    "t1_fail",
    "cut_directed",
    "stable_cut",
    "verified",
    "exact_verified",
)
EFFECTS = (
    "over",
    "fixed",
    "harmed",
    "directed",
    "t1_fail",
    "stable_cut",
    "verified",
    "exact_verified",
)
FINAL = (
    "t2",
    "strict",
    "stable_cut",
    "verified",
    "post_complete",
    "lost",
    "reassigned",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
)


def attempt(p, ops, turn, interior):
    if ops is None:
        return {"status": "relation_rejected"}
    try:
        _q, step = decode(p, ops, turn=turn, interior=interior)
    except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as e:
        return {"status": "solver_failed", "reason": str(e)}
    return {"status": "ok", "step": step}


def mapping_of(p, ref, tr):
    gt, truth = reference(ref)
    g, info = intent_transfer(p, gt, truth, matching=panel_iou_cd(p, gt))
    if (
        compact(matched_ops(g)) != compact(tr["oracle"])
        or info["per_stitch"] != tr["correspondence"]
        or info["n_declared"]
    ):
        raise ValueError("Different source mapping")
    return gt, truth, g


def grade(q, ctx, tr, stats):
    gt, truth, g = ctx
    report, _, seen = checked(q, g)
    if int(report["summary"]["T1"]["status"] == "fail") != stats["t1_fail"]:
        raise ValueError("Different T1")
    t2 = int(
        bool(stats["matched"])
        and seen == {pair(s.a, s.b) for s in q.stitches}
        and t2_from_report(report)
    )
    post, proof = audit(q, gt, truth, tr["correspondence"])
    stable = int(
        stats["cut_directed"]
        and post["post_directed"]
        and post["same_match"] == stats["matched"]
    )
    v = {
        "t2": t2,
        "strict": t2 * stats["complete"],
        "stable_cut": stable,
        "verified": t2 * stable,
    }
    v.update({k: post[k] for k in FINAL if k not in v})
    return v, proof


def assess(p, ev, tr, base, initial):
    stats = dict.fromkeys(KEYS, 0)
    if ev["status"] != "ok":
        stats[ev["status"]] = 1
        return stats, None
    q = restore(p, **ev["step"])
    if displacement(p, q) > 10.00001:
        raise ValueError("Budget exceeded")
    issues = failures(q)
    if issues - initial:
        raise ValueError("New cutting failure")
    before = set(tr["before"])
    bad = {j for j, op in enumerate(tr["oracle"]) if residual(q, op) > 3}
    directed = int(base["complete"] and not bad)
    stats.update(
        valid=1,
        complete=base["complete"],
        matched=len(tr["oracle"]),
        over=len(bad),
        fixed=len(before - bad),
        harmed=len(bad - before),
        directed=directed,
        t1_fail=int(bool(issues)),
        cut_directed=int(directed and not issues),
    )
    return stats, q


def fixed(i, d, r, c, old, stable, ref):
    if (
        not i == d["rank"] == r["rank"] == c["rank"] == old["rank"] == stable["rank"]
        or c["unseen"] != old["unseen"]
        or old["unseen"] != stable["unseen"]
    ):
        raise ValueError("Mismatch")
    orig = old["visual_program"]
    archived = {k: orig[k] if k in orig else stable["visual_program"][k] for k in KEYS}
    if archived["cut_directed"] != stable["visual_program"]["cut_directed"]:
        raise ValueError("Mismatched archive")
    row = {
        "rank": i,
        "unseen": c["unseen"],
        "paths": {},
        "results": {},
        "archive": archived,
    }
    if d["status"] != "ok":
        if orig["valid"]:
            raise ValueError("Missing drawing")
        for a in VARIANTS:
            row[a] = {**dict.fromkeys(KEYS, 0), "generation_rejected": 1}
        return row
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    initial = failures(p)
    methods = plans(p, d["geometry"], r)
    cache = {}

    def apply(ops, turn, interior):
        tightened = bool(interior and ops and any(t[0] != "seam_equal" for t in ops))
        key = (compact(ops), turn, tightened)
        if key not in cache:
            cache[key] = attempt(p, ops, turn, tightened)
        return cache[key]

    # Solve all prediction policies before retrieving the independent operations.
    for a, (m, turn, interior) in VARIANTS.items():
        if m != "declared":
            row["paths"][a] = apply(methods[m], turn, interior)
    tr = control(c)
    ops = tr["oracle"]
    row["paths"]["declared"] = apply(ops, True, False)
    base = c["legal"]["program"]["raw"]
    if len(ops) != base["matched"] or sorted(tr["before"]) != [
        j for j, op in enumerate(ops) if residual(p, op) > 3
    ]:
        raise ValueError("Different transfer")
    ctx = None
    saved = {}
    for a in VARIANTS:
        ev = row["paths"][a]
        key = compact(ev)
        if key not in saved:
            stats, q = assess(p, ev, tr, base, initial)
            ready = None
            if stats["cut_directed"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                metrics, proof = grade(q, ctx, tr, stats)
                stats.update(
                    stable_cut=metrics["stable_cut"],
                    verified=metrics["verified"],
                    exact_verified=base["exact"] * metrics["verified"],
                )
                ready = {"metrics": metrics, "proof": proof}
            saved[key] = (stats, ready)
        row[a], ready = saved[key]
        if ready is not None:
            row["results"][a] = ready
    if row["declared"]["harmed"]:
        raise ValueError("Harmed proposed relation")
    return row


def finish(i, d, c, source, ref):
    if not i == d["rank"] == c["rank"] == source["rank"]:
        raise ValueError("Changed input")
    row = {"rank": i, "unseen": c["unseen"], "paths": {}}
    cache = {}
    ctx = None
    for a in VARIANTS:
        v = source[a]
        row[a] = {**v, **dict.fromkeys(FINAL, 0)}
        if not v["valid"]:
            continue
        step = source["paths"][a]["step"]
        sig = compact(step)
        if sig not in cache:
            if ctx is None:
                p = parse_output(compact(d["geometry"]), "geometry")[0]
                tr = control(c)
                ctx = mapping_of(p, ref, tr)
            q = restore(p, **step)
            cache[sig] = grade(q, ctx, tr, v)
        metrics, proof = cache[sig]
        if any(metrics[k] != v[k] for k in ("stable_cut", "verified")):
            raise ValueError("Changed success")
        row[a].update(metrics)
        row["paths"][a] = proof
    return row


def summarize(rows, full=False):
    summary = []
    contrasts = []
    effects = EFFECTS + (("t2", "strict", "iou_ppm", "f1_ppm") if full else ())
    for tag, g in groups(rows):
        n = len(g)
        for a in VARIANTS if full else ARMS:
            stats = {k: sum(r[a][k] for r in g) for k in g[0][a]}
            if sum(stats[k] for k in KEYS[:4]) != n:
                raise ValueError("Incomplete denominator")
            if full:
                stats["cd_um"] = (
                    round(stats["cd_um"] / stats["valid"]) if stats["valid"] else ""
                )
                for k in ("iou_ppm", "f1_ppm"):
                    stats[k] = round(stats[k] / n)
            summary.append(dict(support=tag, n=n, arm=a, **stats))
        for a, b in PAIRS:
            if full and b == "archive":
                continue
            delta = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in effects
                    ]
                    for r in g
                ]
            )
            for k, col, (avg, lo, hi) in zip(
                effects, delta.T, interval(delta), strict=True
            ):
                contrasts.append(
                    {
                        "support": tag,
                        "n": n,
                        "arm": a,
                        "control": b,
                        "metric": k,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        "tied": int(sum(col == 0)),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return summary, contrasts


def run(paired, refs, pred, grade, solved, stable, out, first, full):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    stream, seal = sources(pred, grade, solved, first)
    cases = cohort(paired, refs)
    original = read(grade / "protocol.json")
    check = read(stable / "protocol.json")
    if (
        read(pred / "protocol.json")["paired"] != digest(paired / "paired.json")
        or check["source"] != seal["source"]
        or check["code"] != digest(Path(__file__).with_name("check_shared_success.py"))
        or check["helpers"] != signature(check["helpers"])
        or check["refs"] != digest(refs)
        or original["refs"] != digest(refs)
        or original["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or original["transfer"] != digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Changed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": seal["source"],
            "stable": digest(stable / "protocol.json"),
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "probe_free_boundary",
                    "free_boundary_lengths",
                    "minimum_seam_radius",
                    "rematch_coupled_images",
                    "score_stitch_program",
                    "score_coupled_images",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    root = out / ("rematch" if full else "solve")
    root.mkdir(exist_ok=True)
    part = "first" if first else "all"
    if full:
        ready = read(out / "solve" / part / "done.json")
        if ready["config"] != digest(out / "protocol.json"):
            raise ValueError("Missing solutions")
    files = {}
    rows = []
    for i, (d, r) in enumerate(stream, 1):
        name = f"case_{i:03d}.json"
        old = read(solved / name)
        prev = read(stable / name)
        if (
            old["source"] != digest(grade / name)
            or seal["files"][name] != digest(solved / name)
            or prev["source"] != seal["files"][name]
        ):
            raise ValueError("Changed record")
        stamp = [seal["files"][name], digest(stable / name)]
        if full:
            raw = out / "solve" / name
            if digest(raw) != ready["files"][name] or read(raw)["source"] != stamp:
                raise ValueError("Changed solve")
            stamp = ready["files"][name]
        path = root / name
        if not path.exists():
            c = read(grade / name)
            result = (
                finish(i, d, c, read(raw), cases[i - 1])
                if full
                else fixed(i, d, r, c, old, prev, cases[i - 1])
            )
            result["source"] = stamp
            record_json(path, json.loads(compact(result)))
        result = read(path)
        if (
            result["rank"] != i
            or result["source"] != stamp
            or result["unseen"] != old["unseen"]
        ):
            raise ValueError("Changed resume")
        result.pop("paths")
        result.pop("results", None)
        rows.append(result)
        files[name] = digest(path)
        if i % 20 == 0:
            print(root.name, i, flush=True)
    table, contrasts = summarize(rows, full)
    dest = root / part
    dest.mkdir(exist_ok=True)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", contrasts)
    record_json(
        dest / "done.json", {"config": digest(out / "protocol.json"), "files": files}
    )
    print("complete", root.name, len(rows), len(table), len(contrasts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "grade", "solved", "stable", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--full", action="store_true")
    run(**vars(p.parse_args()))
