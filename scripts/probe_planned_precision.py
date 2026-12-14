"""Privileged quantization at correctly identified, nonmodal gather addresses only."""

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_pair_readout import project
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade, mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

STEPS = {"hundredth": "0.01", "twentieth": "0.05", "tenth": "0.10", "fifth": "0.20"}
FIELDS = ("valid", "over", "t2", "verified", "joint", "full_rule", "own")


def rounded(v, step):
    origin = Decimal("1.1")
    h = Decimal(step)
    return float(
        origin
        + ((Decimal(str(v)) - origin) / h).to_integral_value(rounding=ROUND_HALF_UP) * h
    )


def commands(ops):
    plans = {k: [] for k in ("continuous", *STEPS)}
    eligible = 0
    for a, b in zip(ops["predicted"], ops["declared"], strict=True):
        ok = a[0] == b[0] == "gather" and a[1] == b[1] and abs(b[3] - 1.1) > 1e-6
        eligible += int(ok)
        plans["continuous"].append(b if ok else a)
        for k, h in STEPS.items():
            plans[k].append([*b[:3], rounded(b[3], h)] if ok else a)
    return plans, eligible


def probe(r, x, e, ref):
    item = r["item"]
    if not item or "other" not in r["tags"]:
        return None
    owner = x["owners"]["program"]
    obj = x["entries"][owner]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    initial = failures(p)
    tr = as_trace(e["proof"][owner]["initial"])
    truth = reference(ref)
    target = expected(*truth)
    plans, n = commands(item["ops"])
    scores = {}
    proofs = {}
    seen = {}
    for m in ("predicted", "values", "mismatched", "declared"):
        k = compact(item["ops"][m])
        v = {f: item["scores"][m][f] for f in FIELDS}
        if k in seen and v != scores[seen[k]]:
            raise ValueError("Contradictory control")
        seen.setdefault(k, m)
        scores[m] = v
    ctx = None
    for m, z in plans.items():
        key = compact(z)
        if key in seen:
            scores[m] = scores[seen[key]]
            proofs[m] = {"reuse": seen[key]}
            continue
        if ctx is None:
            ctx = mapping_of(p, ref, tr)
        ev = project({m: z}, p)[m]
        raw, q = assess(p, ev, tr, e["results"]["program_raw"], initial)
        v = {f: raw.get(f, 0) for f in FIELDS}
        v["full_rule"] = score(target, obj["stitches"], z, tr["correspondence"])["all"][
            "full_rule"
        ]
        final = None
        if q is not None:
            post, final = grade(q, ctx, tr, raw)
            v.update(
                verified=post["verified"],
                t2=post["t2"],
                own=int(all(residual(q, o) <= 3 for o in z)),
            )
            v["joint"] = v["own"] * v["verified"] * v["full_rule"]
        proofs[m] = {"step": ev, "final": final}
        scores[m] = v
        seen[key] = m
    return {
        "eligible": n,
        "programs": plans,
        "scores": scores,
        "proofs": proofs,
        "only": int(plans["continuous"] == item["ops"]["values"]),
    }


def summarize(rows):
    g = [r["item"] for r in rows if r["item"]]
    if not g:
        return {}
    out = []
    for m in g[0]["scores"]:
        z = {k: sum(r["scores"][m][k] for r in g) for k in FIELDS}
        for k in ("verified", "joint"):
            z["kept_" + k] = sum(
                r["scores"][m][k] * r["scores"]["continuous"][k] for r in g
            )
            z["added_" + k] = z[k] - z["kept_" + k]
        z["within_declared"] = sum(
            r["scores"][m]["verified"] * r["scores"]["declared"]["verified"] for r in g
        )
        z["only_nonmodal"] = sum(r["scores"][m]["verified"] * r["only"] for r in g)
        out.append(
            dict(
                method=m,
                n=len(rows),
                other=sum(r["other"] for r in rows),
                complete=len(g),
                eligible=sum(r["eligible"] for r in g),
                exposed=sum(int(r["eligible"] > 0) for r in g),
                **z,
            )
        )
    return {"scores.csv": out}


def run(paired, refs, draw, graded, exchange, out, first):
    rm, rf = inputs(exchange, "all", "exchange_planned_errors")
    _, xf = inputs(draw, "all", "draw_planned_stitches")
    gm, gf = inputs(graded, "all", "evaluate_planned_stitches")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and gm["refs"] == digest(refs)
        and gm["transfer"] == digest(Path("sewable/eval/sewability.py"))
        and rm["paired"] == digest(paired / "paired.json")
        and rm["sources"] == [digest(y / "all/done.json") for y in (draw, graded)]
    ):
        raise ValueError("Source drift")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "exchange_planned_errors",
                    "grade_stitch_vertex",
                    "score_stitch_program",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "run_free_boundary",
                    "draw_port_stream",
                    "free_pair_readout",
                    "solve_local_seam_graph",
                    "guard_cut_geometry",
                )
            ),
            "exchange": digest(exchange / "all/done.json"),
            "steps": STEPS,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "probe_planned_precision")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            v = checked(out, pilot, i)
        else:
            r = checked(exchange, rf, i)
            e = checked(graded, gf, i)
            if r["input"] != gf[name] or e["input"][0] != xf[name]:
                raise ValueError("Case mismatch")
            x = checked(draw, xf, i)
            v = {
                "rank": i,
                "source": stamp,
                "input": rf[name],
                "other": int("other" in r["tags"]),
                "item": probe(r, x, e, ref),
            }
            record_json(out / name, v)
        files[name] = digest(out / name)
        rows.append(v)
        if i % 40 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 388):
        raise ValueError("Reference count")
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "exchange", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
