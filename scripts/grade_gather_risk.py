"""Closed-contour adjudication and paired design bootstrap for predicted gather risk."""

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

PROBS = RISKS[:4]


def rank_law(group, y, z, reps=10000):
    """Bootstrapping garment pairs as units is wrong. Draw whole garments,
    then weight each positive-negative seam comparison by both multiplicities."""
    _, ids = np.unique(group, return_inverse=True)
    n = int(ids.max()) + 1
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if not len(pos) or not len(neg):
        raise ValueError("Need two classes")
    idx = (n * ids[pos, None] + ids[neg]).ravel()
    w = (
        np.random.default_rng(1212)
        .multinomial(n, np.ones(n) / n, size=reps)
        .astype(float)
    )
    w = np.vstack([np.ones(n), w])
    den = (w @ np.bincount(ids[pos], minlength=n)) * (
        w @ np.bincount(ids[neg], minlength=n)
    )
    w = w[den > 0]
    den = den[den > 0]
    columns = []
    for s in z.T:
        diff = s[pos, None] - s[neg]
        score = (diff > 0) + 0.5 * (diff == 0)
        sums = np.bincount(idx, weights=score.ravel(), minlength=n * n).reshape(n, n)
        columns.append(((w @ sums) * w).sum(axis=1) / den)
    return np.column_stack(columns)


def evaluate(records, key):
    y = np.array([x["conflict"] for _, x in records], int)
    z = np.array([[x[k] for k in RISKS] for _, x in records], float)
    group = np.array([i for i, x in records])
    if not len(records) or len(np.unique(y)) < 2:
        return [], []
    scores = rank_law(group, y, z)
    base = {
        **key,
        "designs": len(set(group)),
        "seams": len(group),
        "conflicts": int(y.sum()),
        "fallback": sum(x["fallback"] for _, x in records),
        "resamples": len(scores) - 1,
    }
    out = []
    prob = []
    for i, k in enumerate(RISKS):
        diff = scores[:, 0] - scores[:, i]
        lo, hi = np.percentile(scores[1:, i], [2.5, 97.5])
        a, b = np.percentile(diff[1:], [2.5, 97.5])
        meta = {**base, "metric": k}
        out.append(
            {
                **meta,
                "auc_ppm": round(1e6 * scores[0, i]),
                "lo": round(1e6 * lo),
                "hi": round(1e6 * hi),
                "main_minus_ppm": round(1e6 * diff[0]),
                "delta_lo": round(1e6 * a),
                "delta_hi": round(1e6 * b),
            }
        )
        if k in PROBS:
            s = z[:, i]
            h = s >= 0.5
            prob.append(
                {
                    **meta,
                    "mean_ppm": round(1e6 * s.mean()),
                    "brier_ppm": round(1e6 * np.mean((s - y) ** 2)),
                    "tp": int(y[h].sum()),
                    "fp": int((1 - y[h]).sum()),
                    "fn": int(y[~h].sum()),
                    "tn": int((1 - y[~h]).sum()),
                }
            )
    return out, prob


def release(p, truth, ops, kept, risk, gate):
    result = {}
    for k in ("none", *PROBS, "all"):
        dropped = [
            j
            for j in kept
            if ops[j][0] == "gather"
            and (k == "all" or (k != "none" and risk[j][k] >= 0.5))
        ]
        sol = radius(p, merge(truth, [ops[j] for j in kept if j not in dropped]), True)
        result[k] = {
            "released": len(dropped),
            "feasible": int(within(sol)),
            "proof": sol,
        }
    if result["none"]["feasible"] != gate["protected"] or any(
        not result["none"]["feasible"] <= v["feasible"] <= result["all"]["feasible"]
        for v in result.values()
    ):
        raise ValueError("Inconsistent protection")
    return result


def case(base, old, src, blind, gate):
    entries = {m: {"items": [], "release": {}} for m in ARMS}
    d = base["independent"]["drawing"]
    if d["status"] != "ok":
        if blind["risk"] or gate["ref"]:
            raise ValueError("Credited rejection")
        return entries
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    truth = old["proof"]["independent"]["initial"]["ops"]
    ref = {pair(*v[1:3]): v for v in truth}
    cache = {}
    for m in ARMS:
        codes, ev = policy(base, src, m)
        q = restore(p, **ev["step"])
        ops = expand(obj, codes)
        kept = {i for i, v in enumerate(ops) if residual(q, v) <= 3}
        risk = {t["slot"]: t[m] for t in blind["risk"]}
        if set(risk) != {j for j, v in enumerate(ops) if v[0] == "gather"}:
            raise ValueError("Wrong proposals")
        if gate["ref"]:
            entries[m]["release"] = release(
                p, truth, ops, sorted(kept), risk, gate["by"][m]
            )
        for j, r in risk.items():
            if bool(r["kept"]) != (j in kept):
                raise ValueError("Wrong solved status")
            v = ops[j]
            t = ref.get(pair(*v[1:3]))
            same = t is not None and t[0] == "gather" and tuple(t[1]) == tuple(v[1])
            item = {
                **r,
                "slot": j,
                "matched": int(t is not None),
                "same": int(same),
                "other": int(same and round(t[3], 5) != 1.1),
                "eligible": 0,
                "conflict": 0,
            }
            if same and j in kept:
                if j not in cache:
                    cache[j] = radius(p, [t], True)
                item["single"] = cache[j]
                if within(cache[j]):
                    joint = radius(p, merge([t], [v]), True)
                    item.update(
                        eligible=1, conflict=int(not within(joint)), joint=joint
                    )
            entries[m]["items"].append(item)
    return entries


def summary(rows):
    flow = []
    rank = []
    prob = []
    gates = []
    for m in ARMS:
        items = [(r["rank"], x) for r in rows for x in r[m]["items"]]
        base = {"method": m, "n": len(rows)}
        for subset in ("all", "other"):
            selected = [(i, x) for i, x in items if subset == "all" or x["other"]]
            target = [(i, x) for i, x in selected if x["eligible"]]
            key = {**base, "subset": subset}
            flow.append(
                {
                    **key,
                    "proposals": len(items),
                    "matched": sum(x["matched"] for i, x in items),
                    "same": sum(x["same"] for i, x in selected),
                    "kept": sum(x["kept"] * x["same"] for i, x in selected),
                    "eligible": len(target),
                    "conflicts": sum(x["conflict"] for i, x in target),
                }
            )
            if len(rows) == 500:
                a, b = evaluate(target, key)
                rank += a
                prob += b
        chosen = [r[m] for r in rows if r[m]["release"]]
        conflicts = sum(v["conflict"] for r in chosen for v in r["items"])
        if len(rows) == 500 and (
            len(chosen) != 21
            or conflicts != {"independent": 31, "within": 32}[m]
            or flow[-1]["same"] != 711
        ):
            raise ValueError("Changed cases")
        for k in ("none", *PROBS, "all"):
            dropped = sum(v["release"][k]["released"] for v in chosen)
            found = sum(
                t["conflict"]
                for r in chosen
                for t in r["items"]
                if k == "all" or (k != "none" and t[k] >= 0.5)
            )
            gates.append(
                {
                    **base,
                    "metric": k,
                    "designs": len(chosen),
                    "released": dropped,
                    "conflicts": conflicts,
                    "found": found,
                    "feasible": sum(v["release"][k]["feasible"] for v in chosen),
                }
            )
    files = {"flow.csv": flow, "gates.csv": gates}
    if rank:
        files.update({"rank.csv": rank, "prob.csv": prob})
    return files


def run(base, baseline, pred, grade, gate, blind, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, pf = inputs(pred, part, "predict_gather_contrast")
    gm, cf = inputs(grade, part, "grade_gather_contrast")
    am, af = inputs(gate, part, "bound_seam_acceptance")
    vm, vf = inputs(blind, part, "predict_gather_risk")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or am["grade"] != digest(grade / "protocol.json")
        or not gm["pred"] == vm["pred"] == digest(pred / "protocol.json")
        or gm["baseline"] != digest(baseline / "all/done.json")
    ):
        raise ValueError("Unpaired")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "bound_seam_acceptance",
                    "predict_gather_risk",
                    "free_boundary_lengths",
                    "probe_free_boundary",
                    "predict_seam_hits",
                    "audit_gather_conflicts",
                )
            ),
            "gate": digest(gate / "protocol.json"),
            "blind": digest(blind / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "gate": digest(gate / part / "done.json"),
            "blind": digest(blind / part / "done.json"),
        },
    )
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        key = path.name
        s, old, c, g, v = [
            checked(root, seal, i)
            for root, seal in (
                (pred, pf),
                (baseline, gf),
                (grade, cf),
                (gate, af),
                (blind, vf),
            )
        ]
        if (
            not s["base"] == old["input"] == bf[key]
            or not v["input"] == c["input"] == pf[key]
            or g["input"] != cf[key]
        ):
            raise ValueError("Wrong source")
        meta = {"rank": i, "source": stamp, "input": vf[key], "gate": af[key]}
        if not path.exists():
            result = case(checked(base, bf, i), old, s, v, g)
            record_json(path, {**meta, **result})
        saved = read(path)
        if any(saved[k] != val for k, val in meta.items()):
            raise ValueError("Changed row")
        files[key] = digest(path)
        rows.append(saved)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "pred", "grade", "gate", "blind", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
