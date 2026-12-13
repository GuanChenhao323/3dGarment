"""Compare sealed count-first projections and recheck each lost request at 2.99 mm."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_gather_conflicts import merge
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from count_seam_hits import optimize
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_gather_contrast import FIELDS_COMPARE
from grade_port_stream import FIELDS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_inverse_gather import prior
from predict_seam_hits import ARMS, policy
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

REASONS = ("invalid", "complete", "no_gain", "failed", "numerical", "guard", "accepted")
METRICS = (
    "misses",
    "gain",
    "eligible",
    "before",
    "after",
    "won",
    "lost",
    "recover",
    "removed",
    "ref_won",
    "ref_lost",
    "witness",
    "interior",
    "clean",
    "simultaneous",
)


def certify(p, q, ops, truth, entries, initial):
    keep = [t for t in ops + truth if residual(q, t) <= 3]
    lookup = {pair(*t[1:3]): t for t in ops}
    proofs = []
    for x in entries:
        if x["block"] != "witness":
            continue
        t = truth[x["slot"]]
        op = lookup[pair(*t[1:3])]
        constraints = merge([t, op], keep)
        sol = optimize(p, constraints)
        clean = False
        if sol is not None:
            v = restore(p, sol)
            if any(residual(v, s) > 2.99001 for s in constraints):
                raise ValueError("Bad interior witness")
            clean = not (
                failures(v) - initial
                or _degenerate_edges(v, SolverConfig().min_edge_mm, p)
            )
        proofs.append({"slot": x["slot"], "solution": sol, "clean": int(clean)})
    return proofs


def measure(row, obs, q, r, truth, ops):
    def achieved(pattern):
        return {i for i, t in enumerate(ops) if residual(pattern, t) <= 3}

    a, b = achieved(q), achieved(r)
    if len(ops) - len(a) != row["misses"] or a - b or len(b - a) != row["gain"]:
        raise ValueError("Failed prediction replay")
    if any(
        residual(r, t) > residual(q, t) + 1e-5 for i, t in enumerate(ops) if i not in a
    ):
        raise ValueError("Larger residual")
    ids = {v[0] for v in obs}
    requests = {v[0] for v in obs if v[1]}
    before = {i for i in ids if residual(q, truth[i]) <= 3}
    after = {i for i in ids if residual(r, truth[i]) <= 3}
    pre = {i for i, t in enumerate(truth) if residual(q, t) <= 3}
    post = {i for i, t in enumerate(truth) if residual(r, t) <= 3}
    if before != {v[0] for v in obs if v[3]}:
        raise ValueError("Changed initial hit")
    return {
        "eligible": len(ids),
        "before": len(before),
        "after": len(after),
        "won": len(after - before),
        "lost": len(before - after),
        "recover": len((after - before) & requests),
        "removed": len((before - after) & requests),
        "ref_won": len(post - pre),
        "ref_lost": len(pre - post),
    }


def case(ref, base, old, src, score, audit, loss, pred):
    d = base["independent"]["drawing"]
    raw = score["stats"]["raw"]
    if raw["valid"]:
        obj = d["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        tr = as_trace(old["proof"]["independent"]["initial"])
        truth = tr["oracle"]
        initial = failures(p)
        exact = int(
            contour_key(*structure(obj))
            == contour_key(*structure(json.loads(ref["geometry_text"])))
        )
    ctx = None
    scored = {}
    for m in ARMS:
        row = pred["results"][m]
        reason = row["reason"]
        if reason not in REASONS or (reason == "accepted") != bool(row["gain"]):
            raise ValueError("Wrong outcome")
        stats = score["stats"][m]
        entry = {
            "stats": stats,
            "original": stats,
            "proof": None,
            "reason": reason,
            "certificates": [],
            "diag": dict.fromkeys(METRICS, 0),
        }
        scored[m] = entry
        if reason == "invalid":
            if stats["valid"]:
                raise ValueError("Different rejection")
            continue
        codes, ev = policy(base, src, m)
        ops = expand(obj, codes)
        q = restore(p, **ev["step"])
        candidate = row["event"]
        if reason == "accepted":
            a, r = assess(p, candidate, tr, raw, initial)
            if not a["valid"]:
                raise ValueError("Lost drawing")
            a.update(dict.fromkeys(FINAL, 0))
            if ctx is None:
                ctx = mapping_of(p, ref, tr)
            values, proof = grade(r, ctx, tr, a)
            a.update(values, exact_verified=exact * values["verified"])
            check(a, raw, exact)
            entry.update(stats=a, proof=proof)
        else:
            if ev != candidate:
                raise ValueError("Changed fallback")
            r = q
        obs = (
            audit["obs"]["within"]
            if m in ("program_fixed", "equal")
            else audit["obs"][m]
        )
        if m in ("program_fixed", "equal"):
            # Use the same 711 addresses but do not borrow another policy's request indicator.
            obs = [[i, 0, 0, int(residual(q, truth[i]) <= 3), 0] for i, *_ in obs]
        detail = measure(row, obs, q, r, truth, ops)
        if (
            stats["over"] - entry["stats"]["over"]
            != detail["ref_won"] - detail["ref_lost"]
        ):
            raise ValueError("Wrong reference changes")
        proofs = []
        if m in ("independent", "within"):
            proofs = certify(p, q, ops, truth, loss["result"][m]["drops"], initial)
        entry["certificates"] = proofs
        entry["diag"].update(
            **detail,
            misses=row["misses"],
            gain=row["gain"],
            witness=len(proofs),
            interior=sum(z["solution"] is not None for z in proofs),
            clean=sum(z["clean"] for z in proofs),
            simultaneous=int(
                bool(proofs) and all(residual(r, truth[z["slot"]]) <= 3 for z in proofs)
            ),
        )
    return scored


def summarize(rows):
    summary = []
    diag = []
    tests = []
    for support, g in groups(rows):
        for m in ARMS:
            selected = [v["arms"][m] for v in g]
            key = {"support": support, "n": len(g), "method": m}
            for stage in ("original", "stats"):
                summary.append(
                    {
                        **key,
                        "scope": stage,
                        **aggregate([v[stage] for v in selected], FIELDS),
                        "other_verified": sum(
                            v["other"] * v["arms"][m][stage]["verified"] for v in g
                        ),
                    }
                )
            d = {k: sum(v["diag"][k] for v in selected) for k in METRICS}
            if len(g) == 500 and d["eligible"] != 711:
                raise ValueError("Changed seams")
            diag.append(
                {
                    **key,
                    **d,
                    **{
                        "n_" + k: sum(v["reason"] == k for v in selected)
                        for k in REASONS
                    },
                }
            )
            delta = np.array(
                [
                    [v["stats"][k] - v["original"][k] for k in FIELDS_COMPARE]
                    for v in selected
                ],
                float,
            )
            for j, k in enumerate(FIELDS_COMPARE):
                if k.endswith("_ppm"):
                    delta[:, j] /= 1e6
            for k, z, ci in zip(FIELDS_COMPARE, delta.T, interval(delta), strict=True):
                tests.append(effect(support, m, "original", k, z, ci))
    return {"summary.csv": summary, "audit.csv": diag, "pairs.csv": tests}


def run(paired, refs, base, baseline, src, score, audit, loss, pred, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, sf = inputs(src, part, "predict_gather_contrast")
    sm, cf = inputs(score, part, "grade_gather_contrast")
    _, af = inputs(audit, part, "audit_contrast_transfer")
    _, lf = inputs(loss, part, "trace_gather_losses")
    pm, pf = inputs(pred, part, "predict_seam_hits")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["pred"] != sm["pred"]
        or sm["pred"] != digest(src / "protocol.json")
        or sm["refs"] != digest(refs)
        or sm["baseline"] != digest(baseline / "all/done.json")
        or len(pf) != n
    ):
        raise ValueError("Wrong archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "predict_seam_hits",
                    "grade_gather_contrast",
                    "count_seam_hits",
                    "run_free_boundary",
                    "trace_gather_losses",
                )
            ),
            "pred": digest(pred / "protocol.json"),
            "score": digest(score / "protocol.json"),
            "loss": digest(loss / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "input": digest(pred / part / "done.json"),
            "loss": digest(loss / part / "done.json"),
        },
    )
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        key = f"case_{i:03d}.json"
        old, s, c, a, l, v = [
            checked(root, seal, i)
            for root, seal in (
                (baseline, gf),
                (src, sf),
                (score, cf),
                (audit, af),
                (loss, lf),
                (pred, pf),
            )
        ]
        if (
            not old["input"] == s["base"] == v["base"] == bf[key]
            or not c["input"] == v["input"] == sf[key]
            or a["input"] != cf[key]
            or l["input"] != af[key]
        ):
            raise ValueError("Unpaired")
        meta = {
            "rank": i,
            "source": stamp,
            "input": pf[key],
            "loss": lf[key],
            "unseen": c["unseen"],
            "other": c["other"],
        }
        path = out / key
        if not path.exists():
            arms = case(ref, checked(base, bf, i), old, s, c, a, l, v)
            record_json(path, {**meta, "arms": arms})
        saved = read(path)
        if any(saved[k] != val for k, val in meta.items()):
            raise ValueError("Changed case")
        files[key] = digest(path)
        rows.append(saved)
        if i % 100 == 0:
            print(i, flush=True)
    if len(rows) != n:
        raise ValueError("Lost design")
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "base",
        "baseline",
        "src",
        "score",
        "audit",
        "loss",
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
