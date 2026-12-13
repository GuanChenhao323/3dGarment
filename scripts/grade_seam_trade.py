"""Independently score the relaxed arm with explicit accounting of excess millimetres."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_port_stream import check
from grade_seam_hits import METRICS, REASONS, summarize
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_inverse_gather import prior
from predict_seam_hits import ARMS, policy
from predict_stitch_program import digest, read, record_json
from redistribute_seam_error import upper
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand

COSTS = ("worse", "added_um", "saved_um", "old_um", "new_um", "max_add_um")


def costs(old, new):
    a, b = [np.maximum(0.0, np.asarray(v) - 3.0) for v in (old, new)]
    diff = b - a
    return {
        "worse": int((diff > 1e-5).sum()),
        "added_um": round(1000 * float(np.maximum(diff, 0).sum())),
        "saved_um": round(1000 * float(np.maximum(-diff, 0).sum())),
        "old_um": round(1000 * float(a.sum())),
        "new_um": round(1000 * float(b.sum())),
        "max_add_um": round(1000 * float(diff.max(initial=0.0))),
    }


def measure(p, ops, truth, obs, q, r, item):
    def values(ts, v):
        return np.array([residual(v, t) for t in ts])

    a, b = values(ops, q), values(ops, r)
    x, y = values(truth, q), values(truth, r)
    limits = np.array(
        [
            max(upper(p, t, e), 2.99 if t[0] == "seam_equal" else 0)
            for t, e in zip(ops, a, strict=True)
        ]
    )
    gain = int((a > 3).sum() - (b > 3).sum())
    if (
        np.any((a <= 3) & (b > 3))
        or np.any(b > limits + 1e-5)
        or gain != item["gain"]
        or item["misses"] != int((a > 3).sum())
    ):
        raise ValueError("Invalid blind change")
    ids = {v[0] for v in obs}
    requests = {v[0] for v in obs if v[1]}
    pre, post = [set(np.flatnonzero(v <= 3)) for v in (x, y)]
    wins = post - pre
    losses = pre - post
    return {
        "eligible": len(ids),
        "before": len(ids & pre),
        "after": len(ids & post),
        "won": len(wins & ids),
        "lost": len(losses & ids),
        "recover": len(wins & requests),
        "removed": len(losses & requests),
        "ref_won": len(wins),
        "ref_lost": len(losses),
        "gain": gain,
        "misses": item["misses"],
    }, {"pred": costs(a, b), "ref": costs(x, y)}


def evaluate(ref, d, old, src, score, audit, pred):
    raw = score["stats"]["raw"]
    if raw["valid"]:
        obj = d["independent"]["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        tr = as_trace(old["proof"]["independent"]["initial"])
        exact = int(
            contour_key(*structure(obj))
            == contour_key(*structure(json.loads(ref["geometry_text"])))
        )
        initial = failures(p)
    ctx = None
    results = {}
    for m in ARMS:
        item = pred["results"][m]
        reason = item["reason"]
        stat = score["stats"][m]
        row = {
            "original": stat,
            "stats": stat,
            "proof": None,
            "diag": dict.fromkeys(METRICS, 0),
            "costs": {k: dict.fromkeys(COSTS, 0) for k in ("pred", "ref")},
            "reason": reason,
        }
        results[m] = row
        if (
            reason not in REASONS
            or (reason == "accepted") != bool(item["gain"])
            or (reason == "invalid") == bool(stat["valid"])
        ):
            raise ValueError("Changed eligibility")
        if reason == "invalid":
            continue
        codes, ev = policy(d, src, m)
        q = restore(p, **ev["step"])
        r = q
        if reason == "accepted":
            a, r = assess(p, item["event"], tr, raw, initial)
            if not a["valid"]:
                raise ValueError("Lost projection")
            a.update(dict.fromkeys(FINAL, 0))
            if ctx is None:
                ctx = mapping_of(p, ref, tr)
            value, proof = grade(r, ctx, tr, a)
            a.update(value, exact_verified=exact * value["verified"])
            check(a, raw, exact)
            row.update(stats=a, proof=proof)
        elif ev != item["event"]:
            raise ValueError("Changed fallback")
        obs = audit["obs"].get(m)
        if obs is None:
            obs = [[z[0], 0] for z in audit["obs"]["within"]]
        diag, c = measure(p, expand(obj, codes), tr["oracle"], obs, q, r, item)
        if diag["ref_won"] - diag["ref_lost"] != stat["over"] - row["stats"]["over"]:
            raise ValueError("Unaccounted error")
        row["diag"].update(diag)
        row["costs"] = c
    return results


def report(rows):
    tables = summarize(rows)
    for r in tables["audit.csv"]:
        for k in ("witness", "interior", "clean", "simultaneous"):
            del r[k]
    costs = []
    for tag, g in groups(rows):
        for m in ARMS:
            for key in ("pred", "ref"):
                d = [v["arms"][m]["costs"][key] for v in g]
                costs.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "scope": key,
                        **{
                            k: (max if k == "max_add_um" else sum)(v[k] for v in d)
                            for k in COSTS
                        },
                    }
                )
    tables["costs.csv"] = costs
    return tables


def run(paired, refs, base, baseline, src, score, audit, pred, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, sf = inputs(src, part, "predict_gather_contrast")
    sm, cf = inputs(score, part, "grade_gather_contrast")
    am, af = inputs(audit, part, "audit_contrast_transfer")
    pm, pf = inputs(pred, part, "redistribute_seam_error")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not sm["pred"] == pm["pred"] == digest(src / "protocol.json")
        or sm["refs"] != digest(refs)
        or sm["baseline"] != digest(baseline / "all/done.json")
        or am["grade"] != digest(score / "protocol.json")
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
                    "redistribute_seam_error",
                    "grade_seam_hits",
                    "grade_gather_contrast",
                    "run_free_boundary",
                    "audit_contrast_transfer",
                )
            ),
            "pred": digest(pred / "protocol.json"),
            "audit": digest(audit / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "input": digest(pred / part / "done.json"),
            "audit": digest(audit / part / "done.json"),
        },
    )
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        path = out / f"case_{i:03d}.json"
        key = path.name
        old, s, c, a, v = [
            checked(root, seal, i)
            for root, seal in (
                (baseline, gf),
                (src, sf),
                (score, cf),
                (audit, af),
                (pred, pf),
            )
        ]
        if (
            not old["input"] == s["base"] == v["base"] == bf[key]
            or not c["input"] == v["input"] == sf[key]
            or a["input"] != cf[key]
        ):
            raise ValueError("Unpaired")
        meta = {
            "rank": i,
            "source": stamp,
            "input": pf[key],
            "unseen": c["unseen"],
            "other": c["other"],
            "audit": af[key],
        }
        if not path.exists():
            arms = evaluate(ref, checked(base, bf, i), old, s, c, a, v)
            record_json(path, {**meta, "arms": arms})
        saved = read(path)
        if any(saved[k] != v for k, v in meta.items()):
            raise ValueError("Changed row")
        files[key] = digest(path)
        rows.append(saved)
        if i % 50 == 0:
            print(i, flush=True)
    if len(rows) != n:
        raise ValueError("Dropped design")
    finish(out, part, files, report(rows))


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
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
