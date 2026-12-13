"""Post hoc matched release budget on the full set of blind protected gathers."""

import argparse
from pathlib import Path

import numpy as np
from audit_gather_conflicts import merge
from bound_seam_acceptance import within
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_gather_risk import ARMS, RISKS
from predict_inverse_gather import prior
from predict_seam_hits import policy
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def choose(risks, m):
    keep = {r["slot"]: r[m] for r in risks if r[m]["kept"]}
    if len(keep) != sum(r[m]["kept"] for r in risks):
        raise ValueError("Duplicate slot")
    n = sum(v["conditional"] >= 0.5 for v in keep.values())
    return {k: sorted(keep, key=lambda i: (-keep[i][k], i))[:n] for k in RISKS}


def assess(d, old, src, selection, scored):
    out = {m: {"selected": selection[m], "pool": [], "gate": {}} for m in ARMS}
    drawing = d["independent"]["drawing"]
    if drawing["status"] != "ok":
        return out
    obj = drawing["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    truth = old["proof"]["independent"]["initial"]["ops"]
    lookup = {pair(*t[1:3]): t for t in truth}
    for m in ARMS:
        scores = scored[m]
        codes, ev = policy(d, src, m)
        ops = expand(obj, codes)
        q = restore(p, **ev["step"])
        kept = {i for i, v in enumerate(ops) if residual(q, v) <= 3}
        pool = out[m]["pool"]
        for s in scores["items"]:
            if not s["kept"]:
                continue
            j = s["slot"]
            if j not in kept:
                raise ValueError("Wrong protected set")
            v = ops[j]
            t = lookup.get(pair(*v[1:3]))
            extra = {}
            if t is None:
                state = "unmatched"
            elif s["same"]:
                state = (
                    "unknown"
                    if not s["eligible"]
                    else "conflict"
                    if s["conflict"]
                    else "ok"
                )
            else:
                extra["solo"] = radius(p, [t], True)
                state = "unknown"
                if within(extra["solo"]):
                    extra["joint"] = radius(p, merge([t], [v]), True)
                    state = "ok" if within(extra["joint"]) else "conflict"
            pool.append({"slot": j, "state": state, "other": s["other"], **extra})
        if {v["slot"] for v in pool} != {i for i in kept if ops[i][0] == "gather"}:
            raise ValueError("Incorrect denominator")
        if scores["release"]:
            cache = {}
            for k, ids in selection[m].items():
                key = tuple(sorted(ids))
                if key not in cache:
                    rules = merge(truth, [ops[i] for i in sorted(kept - set(ids))])
                    cache[key] = radius(p, rules, True)
                out[m]["gate"][k] = cache[key]
            if (
                within(out[m]["gate"]["conditional"])
                != scores["release"]["conditional"]["feasible"]
            ):
                raise ValueError("Gate mismatch")
    return out


def counts(v):
    pool = v["pool"]
    keys = v["selected"]
    total = len(pool)
    n = len(keys["conditional"])
    if any(
        len(ids) != n or len(set(ids)) != n or not set(ids) <= {x["slot"] for x in pool}
        for ids in keys.values()
    ):
        raise ValueError("Unequal release")

    def tally(x):
        return np.array(
            [
                len(x),
                sum(s["state"] == "conflict" for s in x),
                sum(s["state"] == "ok" for s in x),
                sum(s["state"] == "unmatched" for s in x),
                sum(s["state"] == "unknown" for s in x),
                sum(s["state"] == "conflict" and s["other"] for s in x),
            ]
        )

    a = tally(pool)
    scores = [tally([s for s in pool if s["slot"] in keys[k]]) for k in RISKS]
    return np.stack([a, *scores, a * (n / max(1, total))])


def summarize(rows):
    output = []
    effects = []
    for m in ARMS:
        items = [r[m] for r in rows]
        x = np.stack([counts(z) for z in items])
        total = x.sum(0)
        if not np.allclose(total[1:, 0], total[1, 0]):
            raise ValueError("Budget mismatch")
        informative = sum(0 < v[1, 0] < v[0, 0] for v in x)
        selected = [z for z in items if z["gate"]]
        common = {
            "method": m,
            "n": len(rows),
            "informative": int(informative),
            "pool": int(total[0, 0]),
            "conflicts": int(total[0, 1]),
            "other": int(total[0, 5]),
            "gate_designs": len(selected),
        }
        diff = x[:, 1:, [1, 5]]
        diff = diff[:, :1] - diff
        indices = np.random.default_rng(1212).multinomial(
            len(x), np.ones(len(x)) / len(x), size=10000
        )
        ci = np.percentile(
            (indices @ diff.reshape(len(x), -1)).reshape(10000, -1, 2),
            [2.5, 97.5],
            axis=0,
        )
        for i, k in enumerate((*RISKS, "random")):
            key = {**common, "metric": k}
            row = total[i + 1]
            output.append(
                {
                    **key,
                    "released": round(row[0]),
                    "caught_milli": round(1000 * row[1]),
                    "compatible_milli": round(1000 * row[2]),
                    "unmatched_milli": round(1000 * row[3]),
                    "unknown_milli": round(1000 * row[4]),
                    "other_milli": round(1000 * row[5]),
                }
            )
            for j, name in enumerate(("all", "other")):
                lo, hi = ci[:, i, j]
                effects.append(
                    {
                        **key,
                        "subset": name,
                        "delta_milli": round(1000 * diff[:, i, j].sum()),
                        "lo": round(1000 * lo),
                        "hi": round(1000 * hi),
                    }
                )
    gates = [
        {
            "method": m,
            "n": len(rows),
            "metric": k,
            "designs": sum(bool(r[m]["gate"]) for r in rows),
            "feasible": sum(within(r[m]["gate"][k]) for r in rows if r[m]["gate"]),
            "released": sum(len(r[m]["selected"][k]) for r in rows if r[m]["gate"]),
        }
        for m in ARMS
        for k in RISKS
    ]
    return {"summary.csv": output, "pairs.csv": effects, "gates.csv": gates}


def run(base, baseline, pred, blind, grade, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, pf = inputs(pred, part, "predict_gather_contrast")
    bm, rf = inputs(blind, part, "predict_gather_risk")
    gm, cf = inputs(grade, part, "grade_gather_risk")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or bm["pred"] != digest(pred / "protocol.json")
        or gm["blind"] != digest(blind / "protocol.json")
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_gather_risk",
                    "predict_gather_risk",
                    "probe_free_boundary",
                    "predict_seam_hits",
                )
            ),
            "grade": digest(grade / "protocol.json"),
            "baseline": digest(baseline / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    n = 8 if first else 500
    plans = []
    for i in range(1, n + 1):
        v = checked(blind, rf, i)
        plans.append({m: choose(v["risk"], m) for m in ARMS})
    record_json(
        out / f"selection_{part}.json",
        {"source": stamp, "blind": digest(blind / part / "done.json"), "plans": plans},
    )
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "selection": digest(out / f"selection_{part}.json"),
            "grade": digest(grade / part / "done.json"),
        },
    )
    files = {}
    rows = []
    for i, plan in enumerate(plans, 1):
        path = out / f"case_{i:03d}.json"
        key = path.name
        s, old, r, c = [
            checked(root, seal, i)
            for root, seal in ((pred, pf), (baseline, gf), (blind, rf), (grade, cf))
        ]
        if (
            not s["base"] == old["input"] == bf[key]
            or r["input"] != pf[key]
            or c["input"] != rf[key]
        ):
            raise ValueError("Unpaired")
        meta = {"rank": i, "source": stamp, "input": cf[key]}
        if not path.exists():
            record_json(path, {**meta, **assess(checked(base, bf, i), old, s, plan, c)})
        row = read(path)
        if any(row[k] != v for k, v in meta.items()) or any(
            row[m]["selected"] != plan[m] for m in ARMS
        ):
            raise ValueError("Wrong row")
        files[key] = digest(path)
        rows.append(row)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "pred", "blind", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
