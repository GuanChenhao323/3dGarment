"""Prioritize source records by posterior risk of the requested native CAD operations."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from mixed_sleeve_area_likelihood import (
    QUAD_NODES, QUAD_WEIGHTS, log_density, predict_side, residual_models,
)
from prepare_recovered_drapes import record_json
from query_mixed_export_disagreements import edited_pair
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric

SEED = 20261205
DRAWS = qmc.Sobol(d=2, scramble=True, seed=SEED).random_base2(4)
RECEIPTS = {"plain": (1.0, 1.0), "both_1.50": (1.5, 1.5)}


def distribution(grid, areas, models):
    """Return the deployed decision and a normalized CDF on the same quadrature nodes."""
    decision, active = predict_side(grid, areas, models)
    if decision is None:
        return None
    obs = np.log(areas)
    nodes = [1.0]
    masses = [log_density(obs - np.log(grid[0][1]), models[0])]
    t = (QUAD_NODES + 1) / 2
    width = grid[-1][0] - grid[0][0]
    for (lo, a), (hi, b) in zip(grid, grid[1:]):
        if a is None or b is None:
            continue
        rest = np.log(a) + t[:, None] * (np.log(b) - np.log(a))
        mass = np.log(QUAD_WEIGHTS * (hi - lo) / (2 * width))
        nodes.extend(lo + t * (hi - lo))
        masses.extend(mass + log_density(obs - rest, models[1]))
    cdf = np.cumsum(np.exp(masses - logsumexp(masses)))
    if abs(1 - cdf[0] - active) > 1e-10 or abs(cdf[-1] - 1) > 1e-10:
        raise ValueError("Posterior disagrees with the frozen readout")
    cdf[-1] = 1.0
    return decision, active, np.asarray(nodes), cdf


def estimate(obs, models, actions_factory):
    sides = []
    for i, grid in enumerate(obs["grid"]):
        part = slice(2 * i, 2 * i + 2)
        nodes = [(q, None if x is None else x[part]) for q, x in grid]
        sides.append(distribution(nodes, obs["areas"][part], models))
    if any(x is None for x in sides):
        return dict(missing=1, class_risk=1, request_risk=1, mean_mm=30)
    actions = actions_factory()
    candidate = tuple(x[0] for x in sides)
    baseline = edited_pair(actions, candidate)

    @cache
    def distance(qs):
        alternative = edited_pair(actions, qs)
        grades = [metric(x, y) for x, y in zip(baseline, alternative)]
        if any(g["status"] != "scored" for g in grades):
            return 1, 30.0
        mm = max(g[k] for g in grades for k in ("cap_mm", "sleeve_mm", "other_mm"))
        return int(any(not g["full"] for g in grades)), min(30.0, mm)

    samples = np.column_stack([
        nodes[np.searchsorted(cdf, DRAWS[:, i], side="right")]
        for i, (_, _, nodes, cdf) in enumerate(sides)
    ])
    loss, mm = np.mean([distance(tuple(row)) for row in samples], axis=0)
    return dict(missing=0, class_risk=1-np.prod([max(x[1], 1-x[1]) for x in sides]),
                request_risk=loss, mean_mm=mm)


def run(a):
    plan = a.cohort / "protocol.json"
    inference = a.likelihood / "protocol.json"
    old = read(inference)
    if old["cohort"] != digest(plan) or old["calibration"] != digest(a.calibration):
        raise ValueError("Unmatched enrollment or calibration")
    models = residual_models(table(a.calibration))["by_role"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", dict(
        cohort=digest(plan), evidence=digest(inference), seed=SEED, draws=len(DRAWS),
        script=digest(Path(__file__)), model=old["model"],
        native=digest(Path(__file__).with_name("test_mixed_missing_gathers.py")),
        comparison=digest(Path(__file__).with_name("query_mixed_export_disagreements.py")),
    ))
    result = []
    roster = read(plan)["roster"]
    for n, item in enumerate(roster[:1] if a.first else roster, 1):
        out = a.out / f"r{n:03}.csv"
        obs_path = a.likelihood / f"r{n:03}_measurements.json"
        if not out.exists():
            observations = read(obs_path)["arms"]
            rows = []
            for arm, received in RECEIPTS.items():
                # The fixture constructs the damaged receipt. Only candidate drafting is
                # exposed to the decision, with no source-side flags, amounts or outcomes.
                def factory():
                    return prepare_actions(a.data, item, received)
                scores = estimate(observations[arm], models, factory)
                rows.append(dict(rank=n, arm=arm, observation=digest(obs_path), **scores))
            atomic_table(out, rows)
        records = table(out)
        if any(r["observation"] != digest(obs_path) for r in records):
            raise ValueError("Changed observations in a resumed run")
        result.extend(records)
    if not a.first:
        atomic_table(a.out / "priorities.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "likelihood", "calibration", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
