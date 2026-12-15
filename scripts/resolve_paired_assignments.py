"""Resolve large equivalence classes after the development panel assignment audit."""

import argparse
import hashlib
from pathlib import Path

from assignment_conflicts import opposite
from bound_paired_assignments import DRAW, bounds, scores
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked as archive
from paired_controls import references
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from predict_stitch_program import collect, digest, record_json
from score_stitch_program import checked, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import solve_local

from sewable.eval.metrics import _geoms, chamfer_2d
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import ARMS, compact

METHODS = {"geometry": ("raw", "equal", "procedure"), "program": ("program",)}


def resolve(p, target, drawings, obs):
    if scores(p, target, drawings, None) != obs:
        raise ValueError("Changed original grade")
    g, graph = target
    a, b = (_geoms(x, 2.0, "centroid") for x in (p, g))
    c = [[chamfer_2d(x.samples, y.samples) for y in b] for x in a]
    indices = {v.name: i for i, v in enumerate(a)}

    def incident(key):
        return tuple(sorted({indices[e[0]] for e in key}))

    keys = {pair(s.a, s.b) for s in p.stitches}
    joins = sorted({incident(key) for key in keys})
    cache = {}

    def observe(x):
        if x not in cache:
            m = {
                "pairs": [
                    (a[i].name, b[j].name, c[i][j]) for i, j in enumerate(x) if j != -1
                ]
            }
            rules, info = intent_transfer(p, g, graph, matching=m)
            matched = next(
                (
                    p.stitches[v["stitch"]]
                    for v in info["per_stitch"]
                    if v["source"] == "gt_match"
                ),
                None,
            )
            hit = incident((matched.a, matched.b)) if matched is not None else None
            cache[x] = (rules, hit)
        return cache[x]

    def check_one(name, q):
        def grade(x):
            rules, hit = observe(x)
            report, valid, seen = checked(q, rules)
            if seen != keys:
                raise ValueError("Incomplete geometric checks")
            bad = next((incident(k) for k in sorted(keys - valid)), None)
            if (bad is None) != bool(t2_from_report(report)):
                raise ValueError("Nonlocal checker failure")
            return bad, hit

        return opposite(c, joins, grade, obs[name], limit=128)

    return {k: check_one(k, q) for k, q in drawings.items()}


def refine(row, text, arm, target, projected, pilot):
    record = {}
    if row["choices"] < 0 or (pilot and row["choices"] > 1):
        p, ops, _ = parse_output(text, arm)
        if arm == "program":
            drawings = {"program": solve_local(p, ops)}
        else:
            drawings = {"raw": p}
            for k in ("equal", "procedure"):
                v = projected["variants"][k]
                if "owner" in v:
                    v = projected["variants"][v["owner"]]
                if v["status"] != "ok":
                    raise ValueError("Unexpected solver failure")
                drawings[k] = solve_local(p, v["operations"])
        record = resolve(p, target, drawings, row["observed"])
    out = {}
    for k in METHODS[arm]:
        low, obs, high = bounds(row, k)
        proof = record.get(k, {"status": "enumerated"})
        if row["choices"] >= 0:
            if (
                proof["status"] == "fixed"
                and low != high
                or proof["status"] == "variable"
                and low == high
            ):
                raise ValueError("Counterexample search disagrees with enumeration")
            status = "enumerated"
        else:
            status = proof["status"]
            if status == "fixed":
                low = high = obs
        out[k] = {
            "low": low,
            "observed": obs,
            "high": high,
            "status": status,
            "proof": proof,
        }
    return out


def summary(rows):
    result = []
    for k in rows[0]:
        seq = [r[k] for r in rows]
        result.append(
            dict(
                method=k,
                n=len(seq),
                **{
                    s: sum(r["status"] == s for r in seq)
                    for s in ("enumerated", "fixed", "variable", "unresolved")
                },
                **{s: sum(r[s] for r in seq) for s in ("low", "observed", "high")},
            )
        )
    return {"bounds.csv": result}


def run(validation, refs, draw, prior, out, first):
    part = "first" if first else "all"
    pm, pf = inputs(prior, part, "bound_paired_assignments")
    stamp = locked(validation / "graded.json", DEVELOPMENT)
    manifest = locked(
        validation / "inputs.json", locked(validation / "plan.json", PLAN)["inputs"]
    )
    cohort(manifest, "val", 500)
    proof = locked(validation / "grade/protocol.json", stamp["protocol"])
    if (
        pm["validation"] != DEVELOPMENT
        or digest(refs) != proof["reference"]
        or digest(draw / "all/done.json") != DRAW
        or not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
    ):
        raise ValueError("Development only")
    _, df = inputs(draw, "all", "project_stitch_addresses")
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
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "prior": digest(prior / "protocol.json"),
            "helpers": signature(
                (
                    "assignment_conflicts",
                    "assignment_envelope",
                    "bound_paired_assignments",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "resolve_paired_assignments")[1]
    files = {}
    rows = []
    for case in cases:
        i = case["rank"]
        name = f"case_{i:03d}.json"
        base = archive(prior, pf, i)
        if old and i <= 8:
            obj = archive(out, old, i)
            if obj["input"] != pf[name]:
                raise ValueError("Changed prior")
        else:
            result = {}
            d = archive(draw, df, i)
            target = reference(targets[case["garment_id"]])
            for arm in ARMS:
                result.update(
                    refine(
                        base[arm],
                        texts[arm][i - 1],
                        arm,
                        target,
                        d["drawings"][arm],
                        first,
                    )
                )
            obj = {"rank": i, "source": h, "input": pf[name], "result": result}
            record_json(out / name, obj)
        files[name] = digest(out / name)
        rows.append(obj["result"])
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "refs", "draw", "prior", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
