"""Transfer reference operations after blind action generation, with greedy replay reuse."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit_direct_feasibility import solve
from compare_vertex_transfer import inputs
from direct_gather_mode import family, finish
from draw_port_stream import checked
from free_pair_readout import project
from grade_port_stream import check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from replay_declared_receiver import STEPS, compareops, policies, summarize
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def changed(plans):
    return {
        k: sum(
            not compareops(a, b) for a, b in zip(plans["independent"], v, strict=True)
        )
        for k, v in plans.items()
    }


def recompute(ref, entry, g):
    stats = g["scores"]["sum"]
    raw = stats["raw"]
    exact = g["exact"]["sum"]
    d = entry["drawing"]
    predicted = stats["independent"]
    r = {
        "raw": raw,
        "reference": 0,
        "cut_witness": 0,
        "solutions": {},
        "proof": {},
        "family": "rejected",
        "changed": dict.fromkeys(STEPS, 0),
        "scores": dict.fromkeys(STEPS, predicted),
    }
    if d["status"] != "ok":
        if raw["valid"] or not predicted["generation_rejected"]:
            raise ValueError("Missing rejection")
        return r
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    proof = g["proof"]["sum"]
    tr = as_trace(proof["initial"])
    ops = tr["oracle"]
    if len(ops) != raw["matched"]:
        raise ValueError("Missing transfer")
    r["family"] = family(ops)
    if raw["complete"]:
        if len(p.stitches) != len(ops):
            raise ValueError("Incomplete transfer")
        bound, r["witness"] = solve(p, ops)
        r.update(reference=bound["feasible"], cut_witness=bound["cut"])
    plans = policies(expand(obj, entry["rules"]["independent"]), ops)
    r["changed"] = changed(plans)
    answers = project({k: v for k, v in plans.items() if r["changed"][k]}, p)
    cache = {compact(v): (stats[k], proof[k]) for k, v in entry["solutions"].items()}
    ctx = None
    for k in STEPS[1:]:
        ev = answers[k] if r["changed"][k] else entry["solutions"]["independent"]
        key = compact(ev)
        if key not in cache:
            v, q = assess(p, ev, tr, raw, failures(p))
            v.update(dict.fromkeys(FINAL, 0))
            detail = None
            if v["valid"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                metrics, detail = grade(q, ctx, tr, v)
                v.update(metrics, exact_verified=exact * metrics["verified"])
            cache[key] = (v, detail)
        r["solutions"][k] = ev
        r["scores"][k], r["proof"][k] = cache[key]
    return r


def validate(row, g, a):
    s = g["scores"]["sum"]
    if row["raw"] != s["raw"] or row["scores"]["independent"] != s["independent"]:
        raise ValueError("Different original drawing")
    if row["raw"]["complete"] and row["family"] != a["family"]:
        raise ValueError("Reference family mismatch")
    for k in STEPS:
        v = row["scores"][k]
        check(v, row["raw"], g["exact"]["sum"])
        if v["verified"] > row["reference"] or (
            not row["changed"][k] and v != s["independent"]
        ):
            raise ValueError("Inconsistent projected score")


def one(task):
    f, meta, d, g, a, old, ref = task
    if not f.exists():
        if meta["reused"]:
            keep = (
                "raw",
                "reference",
                "cut_witness",
                "solutions",
                "proof",
                "family",
                "changed",
                "scores",
                "witness",
            )
            r = {k: old[k] for k in keep if k in old}
        else:
            r = recompute(ref, d["entries"]["sum"], g)
        record_json(f, json.loads(compact({**meta, **r})))
    row = read(f)
    if any(row[k] != v for k, v in meta.items()):
        raise ValueError("Stale output")
    validate(row, g, a)
    return (
        {k: v for k, v in row.items() if k not in ("solutions", "proof", "witness")},
        f.name,
        digest(f),
    )


def run(paired, refs, draw, grade_root, audit, greedy, out, first, workers):
    dm, df = inputs(draw, "all", "verify_part_aux")
    gm, gf = inputs(grade_root, "all", "verify_part_aux")
    am, af = inputs(audit, "all", "audit_part_aux")
    om, of = inputs(greedy, "all", "replay_declared_receiver")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or dm["paired"] != digest(paired / "paired.json")
        or gm["refs"] != digest(refs)
        or gm["input"] != digest(draw / "protocol.json")
        or am["input"] != digest(grade_root / "protocol.json")
        or om["base"] != dm["base"]
        or om["baseline"] != gm["base"]
    ):
        raise ValueError("Mixed runs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **om["helpers"],
                **gm["helpers"],
                **signature(
                    (
                        "replay_declared_receiver",
                        "audit_direct_feasibility",
                        "audit_part_aux",
                        "verify_part_aux",
                        "compare_vertex_transfer",
                        "run_free_boundary",
                        "grade_stitch_vertex",
                    )
                ),
            },
            "sources": [
                digest(t / "all/done.json") for t in (draw, grade_root, audit, greedy)
            ],
            "privileged": "matched operations after blind generation",
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    n = 8 if first else 500
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        d, g, a, old = [
            checked(t, s, i)
            for t, s in ((draw, df), (grade_root, gf), (audit, af), (greedy, of))
        ]
        if (
            d["use"]["sum"] not in ("prefix", "sum")
            or g["input"] != df[name]
            or a["input"] != gf[name]
            or d["old"] != old["drawing"]
            or not g["unseen"] == old["unseen"] == a["unseen"]
            or old["raw"] != g["scores"]["prefix"]["raw"]
            or old["scores"]["independent"] != g["scores"]["prefix"]["independent"]
        ):
            raise ValueError("Lost pairing")
        meta = {
            "rank": i,
            "source": stamp,
            "unseen": g["unseen"],
            "input": gf[name],
            "greedy": of[name],
            "audit": af[name],
            "population": a["family"],
            "reused": int(d["use"]["sum"] == "prefix"),
        }
        tasks.append((out / name, meta, d, g, a, old, ref))
    rows = []
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r, k, h in pool.map(one, tasks):
            rows.append(r)
            files[k] = h
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
    if len(files) != n:
        raise ValueError("Lost cases")
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade_root", "audit", "greedy", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
