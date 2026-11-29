"""Separate bilateral design asymmetry from measurement damage on untouched validation designs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from fit_bilateral_sleeve_factors import posterior_factors
from infer_shared_construction_factors import oriented_lengths
from learn_panel_seam_context import predict
from prepare_recovered_drapes import record_json
from sewable.core.constraints import GATHER_MIN
from transfer_sleeve_witnesses import cap_edges, held_out_models


def run(a):
    fit = json.loads(a.fit.read_text())
    excluded = set().union(*(set(json.loads(q.read_text())["ids"]) for q in a.exclude))
    blocked = {r["design_id"] for r in selected_rows(a.clean, None, excluded).values()}
    blocked.update(fit["designs"])
    allowed = set().union(
        *(set(json.loads(q.read_text())["ids"]) for q in a.only_roster)
    )
    chosen = {}
    seen = set()
    target_truth = {}
    counts = Counter()
    with a.clean.open() as stream:
        for r in map(json.loads, stream):
            rid = r["id"]
            design = r["design_id"]
            if allowed and rid not in allowed:
                continue
            if r["split"] != "val":
                raise ValueError("Not a validation source")
            if design in blocked or design in seen or "__default_body__" not in rid:
                continue
            seen.add(design)
            counts["remaining_designs"] += 1
            geo = json.loads(r["geometry_text"])
            group = cap_edges(geo)
            if not group:
                continue
            counts["four_segments"] += 1
            cs = relations(r["messages"][-1]["content"][0]["text"])
            lengths = oriented_lengths(geo)
            factors = []
            for e in group.values():
                entry = cs.get(pair(*e), [])
                if len(entry) != 1 or entry[0][:3] != [
                    "gather",
                    list(e[0]),
                    list(e[1]),
                ]:
                    break
                factors.append(entry[0][3])
            if len(factors) != 4:
                continue
            counts["four_gathers"] += 1
            if factors[0] != factors[1] or factors[2] != factors[3]:
                continue
            if any(
                abs(lengths[e][0] / f - lengths[e][1]) > 3
                for e, f in zip(group.values(), factors)
            ):
                continue
            role = min(
                group,
                key=lambda k: hashlib.sha256(json.dumps([rid, k]).encode()).digest(),
            )
            index = list(group).index(role)
            y = lengths[group[role]][1]
            ref = factors[index]
            different = factors[0] != factors[2]
            if different and abs(y * ref / factors[(index + 2) % 4] - y) <= 3:
                counts["below_tolerance"] += 1
                continue
            chosen[rid] = r
            target_truth[rid] = (role, ref, y, different)
    nets = held_out_models(
        a.archive, a.training_clean, {r["design_id"] for r in chosen.values()}
    )
    rows = []
    for view, source in [("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)]:
        data = chosen if view == "clean" else selected_rows(source, None, set(chosen))
        for rid, r in data.items():
            role, ref, y, different = target_truth[rid]
            g = json.loads(r["geometry_text"])
            group = cap_edges(g)
            if (
                group != cap_edges(json.loads(chosen[rid]["geometry_text"]))
                or r["messages"][-1] != chosen[rid]["messages"][-1]
            ):
                raise ValueError("Mismatched design twins")
            ld = oriented_lengths(g)
            ls = [ld[e] for e in group.values()]
            obs = np.array([x / z for x, z in ls])
            i = list(group).index(role)
            est, post = posterior_factors(obs, i, fit)
            start = 2 * (i // 2)
            est.update(
                median_all_four=float(np.median(obs)),
                median_target_side=float(np.median(obs[start : start + 2])),
                same_sleeve=float(obs[i ^ 1]),
                median_other_three=float(np.median(np.delete(obs, i))),
                observed=float(obs[i]),
            )
            twin_lengths = (np.array(ls[:2])[:, 1] + np.array(ls[2:])[:, 1]) / 2
            signed = twin_lengths * (obs[:2] / obs[2:] - 1)
            ratio_diff = abs(
                ld[group[role]][1] * (np.median(obs[:2]) / np.median(obs[2:]) - 1)
            )
            labels = relations(json.dumps({"constraints": predict(nets["paired"], g)}))
            available = all(
                len(labels.get(pair(*e), [])) == 1
                and labels[pair(*e)][0][:3] == ["gather", list(e[0]), list(e[1])]
                for e in group.values()
            )
            rows.append(
                {
                    "id": rid,
                    "design": r["design_id"],
                    "view": view,
                    "asymmetry": different,
                    "broken": abs(ld[group[role]][0] / ref - ld[group[role]][1]) > 3,
                    "posterior": post,
                    "scores": {
                        "model": post,
                        "side_means": float(ratio_diff),
                        "both_halves": (
                            float(min(abs(signed)))
                            if signed[0] * signed[1] > 0
                            else 0.0
                        ),
                    },
                    "factor_accuracy": {
                        k: bool(v >= 1 + GATHER_MIN and abs(y * ref / v - y) <= 3)
                        for k, v in est.items()
                    },
                    "available": available,
                    "decisions": {
                        "model": post > 0.5,
                        "side_means": bool(ratio_diff > 3),
                        "both_halves": bool(np.all(signed > 3) or np.all(signed < -3)),
                    },
                }
            )
    summary = {}
    for view in ("clean", "sparse", "broad"):
        for subscope in ("all", "predicted"):
            rs = [
                r
                for r in rows
                if r["view"] == view and (subscope == "all" or r["available"])
            ]
            result = {}
            for cls in (False, True):
                sub = [r for r in rs if r["asymmetry"] == cls]
                result[str(cls)] = {
                    "n": len(sub),
                    "positive": {
                        k: sum(r["decisions"][k] for r in sub)
                        for k in ("model", "side_means", "both_halves")
                    },
                    "factor_pass": {
                        k: sum(r["factor_accuracy"][k] for r in sub)
                        for k in ("shared_model", "separate_model", "mixture_model")
                    },
                }
            pos = np.array([r["posterior"] for r in rs if r["asymmetry"]])
            neg = np.array([r["posterior"] for r in rs if not r["asymmetry"]])
            result["auc"] = (
                float(((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)).mean())
                if len(pos) and len(neg)
                else None
            )
            summary[view + "_" + subscope] = result
    record_json(
        a.out,
        {
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "fit": hashlib.sha256(a.fit.read_bytes()).hexdigest(),
            "excluded_rosters": [
                hashlib.sha256(f.read_bytes()).hexdigest() for f in a.exclude
            ],
            "screening": dict(counts),
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "clean", "sparse", "broad", "archive", "training-clean", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--exclude", type=Path, action="append", required=True)
    p.add_argument("--only-roster", type=Path, action="append", default=[])
    run(p.parse_args())
