"""Sensitivity of sealed development T2 outcomes to tied initial panel assignments."""

import argparse
import csv
import hashlib
from pathlib import Path

from assignment_envelope import assignments
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked as archive
from paired_controls import references
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from predict_stitch_program import collect, digest, read, record_json
from score_stitch_program import ERRORS, checked, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import solve_local

from sewable.eval.metrics import _geoms, chamfer_2d
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import ARMS, compact

DRAW = "31c9ba51db699c016a9cdd43bcf3fbdc1a6bbe408788bf33a446d0708c48a6bd"
LOOK = "dd93ce05d4bb731802c860f1f2d99e24201ead1b08198b071bb43750bfd6a57a"


def alternative_maps(p, g):
    a, b = (_geoms(x, 2.0, "centroid") for x in (p, g))
    c = [[chamfer_2d(x.samples, y.samples) for y in b] for x in a]
    return [
        {"pairs": [(a[i].name, b[j].name, c[i][j]) for i, j in alt]}
        for alt in assignments(c, limit=64)
    ]


def scores(p, target, drawings, matching):
    g, graph = target
    rules, info = intent_transfer(p, g, graph, matching=matching)
    keys = {pair(s.a, s.b) for s in p.stitches}
    n = info["n_gt_match"]
    ans = {}
    for k, q in drawings.items():
        report, _, seen = checked(q, rules)
        ans[k] = int(n > 0 and seen == keys and t2_from_report(report))
    return {"matches": n, **ans}


def arm_scores(text, arm, target, projected, observed, status):
    if status == "generation_rejected":
        try:
            parse_output(text, arm)
        except ERRORS:
            if any(observed.values()) or "invalid" not in projected:
                raise ValueError("Different rejected response")
            return {"choices": 0, "results": [observed]}
        raise ValueError("Unexpected valid response")
    if status not in ("ok", "no_match"):
        raise ValueError("Unaccounted development status")
    p, ops, _ = parse_output(text, arm)
    try:
        options = alternative_maps(p, target[0])
    except OverflowError:
        # The range stays conservative without trusting partial enumeration.
        return {"choices": -1, "results": [observed]}
    if len(options) == 1:
        return {"choices": 1, "results": [observed]}
    if not options:
        raise ValueError("No minimum-cost assignment")
    if arm == "geometry":
        drawings = {"raw": p}
        for k in ("equal", "procedure"):
            v = projected["variants"][k]
            if "owner" in v:
                v = projected["variants"][v["owner"]]
            if v["status"] != "ok":
                raise ValueError("Invalid control")
            drawings[k] = solve_local(p, v["operations"])
    else:
        drawings = {"program": solve_local(p, ops)}
    # Projection is independent of the initial assignment and reused throughout.
    if scores(p, target, drawings, None) != observed:
        raise ValueError("Baseline replay drift")
    results = [scores(p, target, drawings, m) for m in options]
    if observed not in results:
        raise ValueError("Missing frozen assignment")
    return {"choices": len(options), "results": results}


def bounds(row, k):
    obs = row["observed"][k]
    if row["choices"] < 0:
        return 0, obs, 1
    vals = [v[k] for v in row["results"]]
    return min(vals), obs, max(vals)


def summarize(rows):
    out = []
    for arm, k in (
        ("geometry", "raw"),
        ("geometry", "equal"),
        ("geometry", "procedure"),
        ("program", "program"),
    ):
        seq = [r[arm] for r in rows]
        v = [bounds(r, k) for r in seq]
        out.append(
            {
                "method": k,
                "n": len(seq),
                "rejected": sum(r["choices"] == 0 for r in seq),
                "overflow": sum(r["choices"] < 0 for r in seq),
                "tied": sum(r["choices"] > 1 for r in seq),
                "max_choices": max(r["choices"] for r in seq),
                "vary_matches": sum(
                    len({y["matches"] for y in r["results"]}) > 1 for r in seq
                ),
                "low": sum(x[0] for x in v),
                "observed": sum(x[1] for x in v),
                "high": sum(x[2] for x in v),
            }
        )
    return {"bounds.csv": out}


def run(validation, refs, draw, lookup, out, first):
    stamp = locked(validation / "graded.json", DEVELOPMENT)
    plan = locked(validation / "plan.json", PLAN)
    manifest = locked(validation / "inputs.json", plan["inputs"])
    cohort(manifest, "val", 500)
    root = validation / "grade"
    proof = locked(root / "protocol.json", stamp["protocol"])
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(refs) != proof["reference"]
        or digest(root / "scores.csv") != stamp["scores"]
        or digest(draw / "all/done.json") != DRAW
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Unsealed development comparison")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    meta, lf = inputs(lookup, "all", "grade_stitch_addresses")
    if (
        meta["draw"] != digest(draw / "protocol.json")
        or meta["refs"] != proof["reference"]
    ):
        raise ValueError("Wrong control")
    texts = {}
    for j, a in enumerate(ARMS):
        spec, seq = collect(validation, a, manifest)
        if (
            spec != proof[a]
            or hashlib.sha256(compact(seq).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Changed answers")
        texts[a] = seq
    cases = manifest["cases"][: 8 if first else 500]
    targets = references(cases, "val", refs)
    with (root / "scores.csv").open(newline="") as f:
        base = {(int(r["rank"]), r["arm"], r["method"]): r for r in csv.DictReader(f)}
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "validation": DEVELOPMENT,
            "draw": DRAW,
            "lookup": LOOK,
            "helpers": signature(
                (
                    "assignment_envelope",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "paired_controls",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "transfer": digest(Path("sewable/eval/sewability.py")),
        },
    )
    h = digest(out / "protocol.json")
    files = {}
    rows = []
    pilot = None if first else read(out / "first/done.json")
    for c in cases:
        i = c["rank"]
        name = f"case_{i:03d}.json"
        if pilot and i <= 8:
            obj = archive(out, pilot["files"], i)
        else:
            obj = {"rank": i, "source": h}
            d = archive(draw, df, i)
            r = archive(lookup, lf, i)
            if d["design"] != c["design_id"] or r["input"] != df[name]:
                raise ValueError("Wrong rank")
            target = reference(targets[c["garment_id"]])
            for a in ARMS:
                s = base[i, a, "raw" if a == "geometry" else "predicted"]
                obs = {"matches": int(s["matched"])}
                if a == "geometry":
                    obs.update(
                        raw=int(s["t2"]),
                        equal=int(base[i, a, "equal"]["t2"]),
                        procedure=r["results"]["geometry_procedure"]["t2"],
                    )
                else:
                    obs["program"] = int(s["t2"])
                obj[a] = {
                    "observed": obs,
                    **arm_scores(
                        texts[a][i - 1], a, target, d["drawings"][a], obs, s["status"]
                    ),
                }
            record_json(out / name, obj)
        files[name] = digest(out / name)
        rows.append(obj)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "refs", "draw", "lookup", "out"):
        arg.add_argument(name, type=Path)
    arg.add_argument("--first", action="store_true")
    run(**vars(arg.parse_args()))
