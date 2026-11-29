"""Estimate prospective gains and losses before accepting a local sleeve repair."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from calibrate_sleeve_repair_harm import statistics
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from fit_bilateral_sleeve_factors import posterior_factors
from infer_shared_construction_factors import oriented_lengths
from learn_paired_panel_repairs import load
from learn_panel_seam_context import predict
from localize_sleeve_damage import digest
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from repair_localized_sleeves import ARMS, evaluate_case, solve
from score_repair_geometry import samples
from sewable.check.seamline import seam_line_residual
from transfer_sleeve_witnesses import cap_edges, held_out_models

BUDGETS = (0.025, 0.05, 0.10, 0.20, 0.40, 1.0)


class SleevePosterior:
    def __init__(self, observed, fit):
        grid = np.asarray(fit["grid"])
        prior = np.asarray(fit["prior"])
        self.ratios = np.exp(grid)
        self.shared = np.zeros_like(grid)
        self.separate = []
        for noise in fit["noise"]:
            d = abs(np.log(observed)[:, None] - grid - noise["center"])
            lik = sum(
                w * np.exp(-d / b) / (2 * b)
                for w, b in zip(noise["weights"], noise["scales"])
            )
            a, b = lik[0] * lik[1], lik[2] * lik[3]
            self.shared += fit["p_shared"] * prior * a * b
            left, right = prior * a, prior * b
            mass = (1 - fit["p_shared"]) * left.sum() * right.sum()
            if mass > 0:
                self.separate.append((mass, left / left.sum(), right / right.sum()))
        self.total = self.shared.sum() + sum(w for w, _, _ in self.separate)
        if not np.isfinite(self.total) or self.total <= 0:
            raise ValueError("Degenerate joint posterior")
        self.marginal = np.stack([self.shared.copy(), self.shared.copy()])
        for w, l, r in self.separate:
            self.marginal += w * np.stack([l, r])
        self.marginal /= self.total

    def validity(self, lengths):
        ls = np.asarray(lengths)
        return abs(ls[:, 0, None] / self.ratios - ls[:, 1, None]) <= 3

    def score(self, before, after):
        gain = ~before & after
        loss = before & ~after
        safe = ~loss
        sides = (safe[0] & safe[1], safe[2] & safe[3])
        all_safe = self.shared @ (sides[0] & sides[1])
        for w, l, r in self.separate:
            all_safe += w * (l @ sides[0]) * (r @ sides[1])
        marg = self.marginal[[0, 0, 1, 1]]
        lost = (marg * loss).sum(axis=1)
        return {
            "gain": float((marg * gain).sum()),
            "risk": float(np.clip(1 - all_safe / self.total, 0, 1)),
            "independent_risk": float(np.clip(1 - np.prod(1 - lost), 0, 1)),
        }


def other_residuals(q, labels, keys):
    values = {}
    for k, cs in labels.items():
        if k in keys or len(cs) != 1:
            continue
        op = cs[0]
        a, b = (q.edge(tuple(e)).length() for e in op[1:3])
        values[k] = seam_line_residual(op[0], a, b, op[3] if len(op) > 3 else None)
    return values


def choose(actions, metric, budget):
    allowed = [
        a
        for a in actions
        if a["safe_neighbors"] and a[metric] <= budget + 1e-12 and a["gain"] > 1e-9
    ]
    return (
        max(
            allowed,
            key=lambda x: (x["gain"], -x[metric], -x["motion"], -len(x["mask"])),
        )
        if allowed
        else actions[0]
    )


def trial(row, clean, predrow, base, det, fit, net, weights):
    raw_patterns = {}

    def collect(n, q):
        if n in ("pristine", "raw"):
            raw_patterns[n] = q

    check = evaluate_case(
        row, clean, predrow, det["thresholds"], net, weights, fit, export=collect
    )
    if any(
        check[k] != base[k] for k in ("id", "view", "broken", "parse_failure", "active")
    ) or any(check["arms"][k] != base["arms"][k] for k in ARMS):
        raise ValueError("Different underlying CAD ablation")
    raw = raw_patterns["raw"]
    pristine = raw_patterns["pristine"]
    geo = json.loads(row["geometry_text"])
    es = list(cap_edges(geo).values())
    keys = [pair(*e) for e in es]
    known = relations(json.dumps({"constraints": predict(net, geo)}))
    can_move = check["active"] and bool(predrow["scores"])
    sizes = oriented_lengths(geo)
    obs = np.array([sizes[e][0] / sizes[e][1] for e in es])
    posterior = SleevePosterior(obs, fit)
    factors = [posterior_factors(obs, i, fit)[0]["mixture_model"] for i in range(4)]

    def lengths(q):
        return [(q.edge(a).length(), q.edge(b).length()) for a, b in es]

    before = posterior.validity(lengths(raw))
    neighbors = other_residuals(raw, known, keys)
    xy = samples(raw)
    steady = np.linalg.norm(xy - samples(pristine), axis=1) <= 1e-6
    actions = []
    patterns = []
    for n in range(5 if can_move else 1):
        for mask in combinations(range(4), n):
            q = solve(raw, geo, known, weights, keys, factors, mask, can_move)
            pts = samples(q)
            if any(np.array_equal(pts, p) for _, p in patterns):
                continue
            risk = posterior.score(before, posterior.validity(lengths(q)))
            next_values = other_residuals(q, known, keys)
            actions.append(
                {
                    "mask": list(mask),
                    "motion": float(np.linalg.norm(pts - xy, axis=1).max()),
                    **risk,
                    "safe_neighbors": all(
                        next_values[k] <= 3 + 1e-8
                        for k, v in neighbors.items()
                        if v <= 3
                    ),
                }
            )
            patterns.append((q, pts))
    chosen = {
        f"{metric}_{b}": choose(actions, metric, b)
        for b in BUDGETS
        for metric in ("risk", "independent_risk")
    }
    # The program and clean boundary enter only the measured outcomes after ranking.
    truth = clean["messages"][-1]["content"][0]["text"]
    _, graph = decode(truth, clean["geometry_text"])
    valid = valid_seams(raw, graph)[0]
    pv = valid_seams(pristine, graph)[0]
    measurements = {}
    for a, (q, pts) in zip(actions, patterns):
        final = valid if np.array_equal(pts, xy) else valid_seams(q, graph)[0]
        moves = np.linalg.norm(pts - xy, axis=1)
        measurements[tuple(a["mask"])] = {
            "recovered": [
                i
                for i, k in enumerate(keys)
                if k in pv and k not in valid and k in final
            ],
            "lost": len(valid - final),
            "untouched_over_1mm": int((moves[steady] > 1).sum()),
            "max_move_mm": a["motion"],
        }
    arms = {
        k: {**measurements[tuple(v["mask"])], "mask": v["mask"]}
        for k, v in chosen.items()
    }
    # Outcome-blind the deployed arms; this oracle measures the candidate set's ceiling.
    oracle = max(
        actions,
        key=lambda x: (
            int(
                not measurements[tuple(x["mask"])]["lost"]
                and not measurements[tuple(x["mask"])]["untouched_over_1mm"]
            ),
            len(measurements[tuple(x["mask"])]["recovered"]),
            -x["motion"],
        ),
    )
    arms["candidate_oracle"] = measurements[tuple(oracle["mask"])]
    for k in ("mixture", "known_damage", "all_four"):
        arms[k] = check["arms"][k]
    return {
        "id": row["id"],
        "view": predrow["view"],
        "broken": check["broken"],
        "arms": arms,
        "actions": [{**a, "measured": measurements[tuple(a["mask"])]} for a in actions],
    }


def run(a):
    det = json.loads((a.detection / "results.json").read_text())
    reg = json.loads((a.detection / "registration.json").read_text())
    if (
        det["registration"] != digest(a.detection / "registration.json")
        or reg["fit"] != digest(a.fit)
        or reg["predictor"] != digest(a.archive / "paired.pt")
    ):
        raise ValueError("Unmatched detector and fit")
    rp = json.loads((a.risk / "protocol.json").read_text())
    if rp["detector"] != digest(a.detection / "results.json") or rp[
        "weights"
    ] != digest(a.weights):
        raise ValueError("Different calibrated solver")
    fit = json.loads(a.fit.read_text())
    weights, _ = load(a.weights)
    records = [r for r in det["rows"] if r["cohort"] == a.cohort]
    ids = {r["id"] for r in records}
    if a.roster:
        ids &= set(json.loads(a.roster.read_text())["ids"])
    ids = set(sorted(ids)[: a.limit])
    cases = {}
    if not ids:
        raise ValueError("Empty cohort")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "solver": digest(Path(__file__).with_name("repair_localized_sleeves.py")),
            "risk_source": digest(a.risk / "protocol.json"),
            "cohort": a.cohort,
            "roster": digest(a.roster) if a.roster else None,
            "limit": a.limit,
            "budgets": list(BUDGETS),
            "primary": "maximum predicted recovered joins with shared-factor probability of any lost cap join at most 0.10; deterministic other seams protected",
        },
    )
    clean = selected_rows(a.clean, None, ids)
    net = held_out_models(
        a.archive, a.training_clean, {r["design_id"] for r in clean.values()}
    )["paired"]
    for view, src in (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)):
        rows = clean if view == "clean" else selected_rows(src, None, ids)
        for r in records:
            rid = r["id"]
            if rid not in ids or r["view"] != view:
                continue
            name = rid.split("__")[-1].split(":")[0] + "_" + view + ".json"
            file = a.out / name
            if not file.exists():
                base = json.loads((a.risk / (a.cohort + "_" + name)).read_text())
                record_json(
                    file, trial(rows[rid], clean[rid], r, base, det, fit, net, weights)
                )
            cases.setdefault(rid, {})[view] = json.loads(file.read_text())
    names = next(iter(cases.values()))["clean"]["arms"]
    record_json(a.out / "summary.json", {k: statistics(cases, k) for k in names})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "risk",
        "detection",
        "fit",
        "archive",
        "training-clean",
        "weights",
        "clean",
        "sparse",
        "broad",
        "out",
    ):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--cohort", choices=("calibration", "test"), required=True)
    p.add_argument("--roster", type=Path)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
