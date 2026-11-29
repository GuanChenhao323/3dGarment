"""Use clean twins to separate localization, displacement direction, and the step bound."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import (
    bounded_step,
    coordinates,
    features,
    implicated_edges,
    incident_slots,
    load,
)
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def oracle_steps(truth, predicted, covered):
    norm = np.linalg.norm(truth, axis=1)
    dot = np.sum(truth * predicted, axis=1)
    length2 = np.sum(predicted**2, axis=1)
    scale = np.zeros_like(dot)
    np.divide(dot, length2, out=scale, where=length2 > 0)
    pred_length = np.sqrt(length2)
    axis = predicted / np.maximum(pred_length, 1e-12)[:, None]
    projection = np.clip(np.sum(truth * axis, axis=1), 0, 5)
    true_axis = truth / np.maximum(norm, 1e-12)[:, None]
    ball = truth * np.minimum(1.0, 5 / np.maximum(norm, 1e-12))[:, None]
    return {
        "all_slots": predicted,
        "exact_support": predicted * (norm > 1e-7)[:, None],
        "exact_ray_scale": predicted * np.clip(scale, 0, 1)[:, None],
        "exact_distance_on_predicted_ray": axis * projection[:, None],
        "exact_heading_with_predicted_budget": true_axis
        * np.minimum(pred_length, norm)[:, None],
        "exact_direction_covered": ball if covered else np.zeros_like(ball),
        "exact_direction_all": ball,
        "exact_slots": truth,
    }


def evaluate(d, c, models, archive, prediction=None):
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    if d["messages"][-1] != c["messages"][-1]:
        raise ValueError("Different twin program")
    target = d["messages"][-1]["content"][0]["text"]
    geometry = json.loads(d["geometry_text"])
    original = {p["name"]: p for p in json.loads(c["geometry_text"])["panels"]}
    raw, graph = decode(target, d["geometry_text"])
    clean, _ = decode(target, c["geometry_text"])
    flagged = (
        implicated_edges(geometry, relations(prediction))
        if prediction is not None
        else None
    )
    qs = {}
    for name, key, xy, x, n in features(geometry, {}):
        truth = coordinates(original[name]) - xy
        delta = (
            bounded_step(x[:n], models[key]["geometry"])
            if key in models
            else np.zeros_like(xy)
        )
        steps = oracle_steps(truth, delta, key in models)
        if flagged is not None:
            panel = raw.panels[name]
            counts = [
                len(e.pts) - 2 if e.kind in ("quadratic", "cubic") else 0
                for e in panel.edges
            ]
            active = incident_slots(
                name, len(panel.vertices), panel.endpoints, counts, flagged
            )
            selected = delta * active[:, None]
            doubled = 2 * selected
            steps["generator"] = selected
            steps["generator_2x_max10"] = doubled
            steps["generator_2x_max5"] = (
                doubled
                * np.minimum(1, 5 / np.maximum(1e-12, np.linalg.norm(doubled, axis=1)))[
                    :, None
                ]
            )
        for arm, step in steps.items():
            if arm not in qs:
                qs[arm] = raw.copy()
            panel = qs[arm].panels[name]
            inner = [
                (e, k)
                for e in panel.edges
                if e.kind in ("quadratic", "cubic")
                for k in range(1, len(e.pts) - 1)
            ]
            actual = np.array([*panel.vertices, *(e.pts[k] for e, k in inner)])
            np.testing.assert_allclose(actual, xy, rtol=0, atol=1e-7)
            if np.any(step):
                points = xy + step
                panel.vertices = points[: len(panel.vertices)].copy()
                for (edge, k), value in zip(
                    inner, points[len(panel.vertices) :], strict=True
                ):
                    edge.pts[k] = value.copy()
                panel.sync_edges()
    valid_clean, _ = valid_seams(clean, graph)
    valid_raw, _ = valid_seams(raw, graph)
    labels = relations(target)
    broken = {
        k: {
            p
            for p in valid_clean - valid_raw
            if p in labels and len(labels[p]) == 1 and labels[p][0][0] == k
        }
        for k in ("seam_equal", "gather")
    }
    ref, start = samples(clean), samples(raw)
    unchanged = np.linalg.norm(start - ref, axis=1) <= 1e-6
    arms = {}
    for arm, q in {**qs, "clean": clean}.items():
        degenerate = arm != "clean" and bool(
            _degenerate_edges(q, SolverConfig().min_edge_mm, raw)
        )
        if degenerate:
            q = raw
        valid, _ = valid_seams(q, graph)
        errs = np.linalg.norm(samples(q) - ref, axis=1)
        recovered = {k: len(v & valid) for k, v in broken.items()}
        arms[arm] = dict(
            mae=float(errs.mean()),
            lost=len(valid_raw - valid),
            lost_valid_on_clean_and_raw=len((valid_raw & valid_clean) - valid),
            untouched_over_1mm=int((errs[unchanged] > 1).sum()),
            recovered=recovered,
            fallback=degenerate,
        )
    for arm in ("all_slots", "generator") if prediction is not None else ("all_slots",):
        for k in ("mae", "lost", "untouched_over_1mm", "recovered", "fallback"):
            v, exp = arms[arm][k], archive["arms"][arm][k]
            if not (abs(exp - v) < 1e-8 if k == "mae" else v == exp):
                raise ValueError(
                    f"Regressor replay mismatch on {d['id']} {arm} {k}: {v} vs {exp}"
                )
    return {
        "id": d["id"],
        "broken": {k: len(v) for k, v in broken.items()},
        "arms": arms,
    }


def run(a):
    protocol = json.loads((a.support / "protocol.json").read_text())
    full = set(json.loads(a.roster.read_text())["ids"])
    clean, damaged = (selected_rows(p, None, full) for p in (a.clean, a.damaged))
    if (
        view_identity(clean) != protocol["clean"]
        or view_identity(damaged) != protocol["damage"]
    ):
        raise ValueError("Different frozen geometry")
    if hashlib.sha256(a.weights.read_bytes()).hexdigest() != protocol["weights"]:
        raise ValueError("Different displacement predictor")
    models, _ = load(a.weights)
    preds = selected_rows(a.predictions, None, full) if a.predictions else {}
    if preds:
        packed = [(k, r["text"]) for k, r in sorted(preds.items())]
        if (
            hashlib.sha256(json.dumps(packed).encode()).hexdigest()
            != protocol["predictions"]["generator"]
        ):
            raise ValueError("Different generator predictions")
    a.out.mkdir(parents=True, exist_ok=True)
    ids = sorted(protocol["ids"], key=lambda k: hashlib.sha256(k.encode()).digest())
    record_json(
        a.out / "protocol.json",
        {
            "clean": protocol["clean"],
            "damage": protocol["damage"],
            "weights": protocol["weights"],
            "ids": ids,
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "predictions": protocol["predictions"]["generator"] if preds else None,
        },
    )
    for rid in ids[: a.limit]:
        name = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        if (a.out / name).exists():
            continue
        record_json(
            a.out / name,
            evaluate(
                damaged[rid],
                clean[rid],
                models,
                json.loads((a.support / name).read_text()),
                preds[rid]["text"] if preds else None,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "damaged", "support", "weights", "roster", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--predictions", type=Path)
    run(p.parse_args())
