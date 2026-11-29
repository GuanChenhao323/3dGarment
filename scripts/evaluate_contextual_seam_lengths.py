"""Infer hidden seam lengths from other visible edges and test near the ease/gather boundary."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice, product
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from paired_panel_prior import lookup, read_pairs
from panel_shape_prior import load_models, proposal, topology
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def selected_rows(path, limit, roster):
    if roster is None:
        return by_id(Path(path), limit)
    rows = {}
    with Path(path).open() as stream:
        for row in map(json.loads, stream):
            if row["id"] in roster:
                if row["id"] in rows:
                    raise ValueError("Duplicate holdout input")
                rows[row["id"]] = row
            if len(rows) == len(roster):
                break
    if rows.keys() != roster:
        raise ValueError("Incomplete holdout input")
    return rows


def shape_shift(row, base, partners):
    obj = json.loads(row["geometry_text"])
    neutral = {"constraints": [["seam_equal", a, b] for a, b, *_ in obj["stitches"]]}
    p, _, issues = text_to_pattern(
        json.dumps(neutral), geometry_text=row["geometry_text"]
    )
    if schema_violations(issues):
        raise ValueError("Invalid observed panel geometry")
    models, _ = lookup(obj, base, partners, "attributed")
    q, _ = proposal(p, obj, models)
    return {
        tuple(e): q.edge(tuple(e)).length() - p.edge(tuple(e)).length()
        for a, b, *_ in obj["stitches"]
        for e in (a, b)
    }


def geometry(row, outline=False):
    obj = json.loads(row["geometry_text"])
    lengths = {}
    stitches = []
    for a, b, _, la, lb in obj["stitches"]:
        stitches.append(pair(a, b))
        for key, value in ((tuple(a), la), (tuple(b), lb)):
            if key in lengths and lengths[key] != value:
                raise ValueError("Different lengths for the same indexed edge")
            lengths[key] = value
    edges = tuple(sorted(lengths))
    if outline:
        chords = {}
        for panel in obj["panels"]:
            xy = np.array(panel["verts"])
            endpoints = panel.get(
                "ep", [(i, (i + 1) % len(xy)) for i in range(len(xy))]
            )
            for index, (a, b) in enumerate(endpoints):
                edge = (panel["name"], index)
                if edge not in lengths:
                    chords[edge] = float(np.linalg.norm(xy[b] - xy[a]))
        edges += tuple(sorted(chords))
        lengths.update(chords)
    layout = tuple(sorted(topology(p) for p in obj["panels"]))
    signature = (layout, tuple(sorted(stitches)))
    indices = {e: i for i, e in enumerate(edges)}
    return (
        signature,
        edges,
        np.array([lengths[e] for e in edges]),
        {(indices[a], indices[b]) for a, b in stitches},
    )


def borderline(v, k):
    a, b = v[list(k)]
    return min(a, b) > 0 and 1.05 <= max(a, b) / min(a, b) <= 1.15


@dataclass
class MaskedSubspace:
    center: np.ndarray
    basis: np.ndarray
    noise: np.ndarray
    keep: np.ndarray
    cols: tuple

    def predict(self, values):
        x = np.atleast_2d(values)
        h = self.basis[self.keep] / self.noise[self.keep, None]
        y = (x[:, self.keep] - self.center[self.keep]) / self.noise[self.keep]
        identity = np.eye(h.shape[1])
        estimates = []
        for sample in y:
            weights = np.ones_like(sample)
            for _ in range(12):
                latent = np.linalg.solve(
                    h.T @ (weights[:, None] * h) + identity, h.T @ (weights * sample)
                )
                residual = np.abs(sample - h @ latent)
                updated = np.minimum(1.0, 1.345 / np.maximum(residual, 1e-10))
                if np.max(np.abs(updated - weights)) < 1e-5:
                    break
                weights = updated
            estimates.append(
                self.center[list(self.cols)] + self.basis[list(self.cols)] @ latent
            )
        return np.array(estimates) if values.ndim == 2 else estimates[0]


def fit_predictor(rows, cols, robust=False, calibration_views=()):
    """Reserve independent clean designs for per-edge absolute error calibration."""
    train, cal = [np.array([v for held, v in rows if held == t]) for t in (False, True)]
    if len(train) < 32 or len(cal) < 12:
        return None
    keep = np.ones(train.shape[1], dtype=bool)
    keep[list(cols)] = False
    if not np.any(keep):
        return None
    if robust:
        center, scale = train.mean(axis=0), train.std(axis=0).clip(1.0)
        x = (train - center) / scale
        _, singular, vt = np.linalg.svd(x, full_matrices=False)
        energy = np.cumsum(singular**2)
        rank = int(np.searchsorted(energy, 0.99 * energy[-1])) + 1
        axes = vt[:rank]
        noise = np.maximum(1.0, np.std((x - (x @ axes.T) @ axes) * scale, axis=0))
        basis = scale[:, None] * axes.T * singular[:rank] / np.sqrt(len(train) - 1)
        model = MaskedSubspace(center, basis, noise, keep, cols)
    else:
        x, y = train[:, keep], train[:, cols]
        mean, scale = x.mean(axis=0), x.std(axis=0).clip(1.0)
        x = (x - mean) / scale
        coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean(axis=0)))
        model = (keep, mean, scale, coef, y.mean(axis=0))

    def radius(view):
        if view.shape != cal.shape:
            raise ValueError("Mismatched calibration geometry")
        errors = np.abs(infer(model, view) - cal[:, cols])
        return np.quantile(errors, 0.95, axis=0, method="higher")

    return (
        model,
        np.maximum.reduce([radius(cal), *(radius(v) for v in calibration_views)]),
        [len(train), len(cal)],
    )


def infer(model, values):
    if isinstance(model, MaskedSubspace):
        return model.predict(values)
    keep, mean, scale, coef, intercept = model
    return ((values[..., keep] - mean) / scale) @ coef + intercept


def grade(c, gt):
    if c is None or c[0] != gt[0]:
        return False
    if c[0] == "seam_equal":
        return True
    return (
        c[1:3] == gt[1:3]
        and abs(c[3] - gt[3]) <= (0.10 if gt[0] == "gather" else 0.02) + 1e-9
    )


def agreed_promotion(original, updated, raw):
    return (
        original is not None
        and updated is not None
        and original[0] == "ease"
        and updated[0] == "gather"
        and original[:3] == raw[:3]
        and original[1:3] == updated[1:3]
    )


def stable_transition(
    edges, observed, restored, shape_shift_mm, replaced, original, mode, witnesses=None
):
    """Check whether both edge-length proposals imply the same directed change."""
    raw = length_relation(*edges, *observed)
    proposed = length_relation(*edges, *restored)
    if (
        original is None
        or original[:3] != raw[:3]
        or {original[0], proposed[0]} != {"ease", "gather"}
        or original[1:3] != proposed[1:3]
    ):
        return original, None
    shape = np.asarray(observed, dtype=float) + np.asarray(shape_shift_mm, dtype=float)
    if mode == "replaced":
        shape = np.where(replaced, shape, restored)
    lo, hi = np.minimum(shape, restored), np.maximum(shape, restored)
    if witnesses:
        for i, w in enumerate(witnesses):
            if w:
                lo[i] = min(lo[i], w["range_mm"][0])
                hi[i] = max(hi[i], w["range_mm"][1])
    if np.min(lo) <= 0:
        return original, None
    corners = list(product(*zip(lo, hi, strict=True)))
    long_side = edges.index(proposed[1])
    ratios = [v[long_side] / v[1 - long_side] for v in corners]
    stable = all(length_relation(*edges, *v)[:3] == proposed[:3] for v in corners)
    return (proposed if stable else original), {
        "lower_mm": lo.tolist(),
        "upper_mm": hi.tolist(),
        "ratio_range": [min(ratios), max(ratios)],
        "stable": stable,
        "proposed": proposed,
        **({"witnesses": witnesses} if witnesses else {}),
    }


def independent_witnesses(geometry_text, refs, replaced, estimate, regular):
    panels = {p["name"]: p for p in json.loads(geometry_text)["panels"]}
    result = []
    for i, (name, edge) in enumerate(refs):
        panel = panels[name]
        if topology(panel) in regular:
            xy = np.array(panel["verts"])
            ends = panel.get("ep", [(j, (j + 1) % 4) for j in range(4)])
            a, b = ends[(edge + 2) % 4]
            other = float(np.linalg.norm(xy[a] - xy[b]))
            result.append(
                {
                    "source": "opposite_straight_edge",
                    "range_mm": [other - 1.0, other + 1.0],
                }
            )
        elif not replaced[i]:
            value = float(estimate[i])
            result.append({"source": "masked_estimate", "range_mm": [value, value]})
        else:
            result.append(None)
    return result


def paired_changes(trace, ids):
    gids = list(ids)
    offsets = {gid: i for i, gid in enumerate(gids)}
    counts = np.zeros((len(gids), 2), dtype=int)
    for seam in trace:
        gt, original, updated = (seam[k] for k in ("true", "original", "updated"))
        delta = int(grade(updated, gt)) - int(grade(original, gt))
        counts[offsets[seam["id"]], 0] += delta
        if agreed_promotion(original, updated, seam["raw"]):
            counts[offsets[seam["id"]], 1] += delta
    rng = np.random.default_rng(2307)
    bootstrap = (
        counts[rng.integers(len(gids), size=(4000, len(gids)))].mean(axis=1) * 100
    )
    return {
        name: {
            "garments": len(gids),
            "improved": int(sum(counts[:, i] > 0)),
            "worsened": int(sum(counts[:, i] < 0)),
            "net_matches_per_100_garments": float(100 * counts[:, i].mean()),
            "interval": np.quantile(bootstrap[:, i], [0.025, 0.975]).tolist(),
        }
        for i, name in enumerate(("all_contextual_substitutions", "agreed_promotions"))
    }


def run(a):
    # Register topology and candidate indices from inputs, before reading any targets.
    requests, forbidden = defaultdict(set), set()
    regular = (
        set(json.loads(a.regular_witness.read_text())["supported"])
        if a.regular_witness
        else set()
    )
    roster = set(json.loads(a.roster.read_text())["ids"]) if a.roster else None
    base, partners = (
        (load_models(a.prior)["conditional"], read_pairs(a.pairs))
        if a.prior
        else (None, None)
    )
    for _, records, _ in a.view:
        for row in selected_rows(records, a.limit, roster).values():
            forbidden.add(row["design_id"])
            key, _, v, pairs = geometry(row, a.outline_context)
            requests[key].update(k for k in pairs if borderline(v, k))
    banks, seen, calibration_ids = defaultdict(list), set(), defaultdict(list)
    with a.train.open() as f:
        for r in map(json.loads, islice(f, 16000)):
            design = r["design_id"]
            if (
                r["split"] != "train"
                or design in forbidden
                or r["meta"].get("perturb_geometry")
            ):
                raise ValueError("Invalid training source")
            if "__default_body__" not in r["id"] or design in seen:
                continue
            seen.add(design)
            signature, _, lengths, _ = geometry(r, a.outline_context)
            if requests.get(signature):
                held = hashlib.sha256(design.encode()).digest()[0] % 4 == 0
                banks[signature].append((held, lengths))
                if held:
                    calibration_ids[signature].append(r["id"])
    calibration_views = defaultdict(list)
    wanted = {gid: key for key, ids in calibration_ids.items() for gid in ids}
    for path in a.calibrate_source:
        noisy = {}
        with path.open() as f:
            for row in map(json.loads, islice(f, 16000)):
                gid = row["id"]
                if gid not in wanted:
                    continue
                signature, _, lengths, _ = geometry(row, a.outline_context)
                if (
                    gid in noisy
                    or signature != wanted[gid]
                    or row["split"] != "train"
                    or row["design_id"] in forbidden
                    or not row["meta"].get("perturb_geometry")
                ):
                    raise ValueError("Invalid corrupted training twin")
                noisy[gid] = lengths
        if noisy.keys() != wanted.keys():
            raise ValueError("Missing corrupted training twins")
        for key, ids in calibration_ids.items():
            calibration_views[key].append(np.array([noisy[gid] for gid in ids]))
    models = {
        (signature, k): fit_predictor(
            bank, k, a.robust_context, calibration_views[signature]
        )
        for signature, bank in banks.items()
        for k in requests[signature]
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "selection_protocol.json",
        {
            "band": [1.05, 1.15],
            "whole_seam_masked": True,
            **({"test_unreplaced_estimates": True} if a.test_unreplaced else {}),
            **(
                {
                    "regular_witness": hashlib.sha256(
                        a.regular_witness.read_bytes()
                    ).hexdigest()
                }
                if a.regular_witness
                else {}
            ),
            **(
                {"transition_agreement": a.transition_agreement}
                if a.transition_agreement
                else {}
            ),
            **({"unstitched_edge_chords": True} if a.outline_context else {}),
            "robust_context": a.robust_context,
            **(
                {"calibration_views": [str(p.parent.name) for p in a.calibrate_source]}
                if a.calibrate_source
                else {}
            ),
            "shape_corroboration": base is not None,
            "views": [v[0] for v in a.view],
            "roster_sha256": hashlib.sha256(a.roster.read_bytes()).hexdigest()
            if a.roster
            else None,
        },
    )
    record_json(
        a.out / "fit.json",
        {
            "training_designs": len(seen),
            "supported_models": sum(m is not None for m in models.values()),
            "protocol": "masked-seam-ridge-v1",
        },
    )
    for name, records, preds in a.view:
        truth_rows = selected_rows(records, a.limit, roster)
        predictions = (
            selected_rows(preds, a.limit, roster) if preds != "length" else None
        )
        if predictions is not None and truth_rows.keys() != predictions.keys():
            raise ValueError("Mismatched view and predictions")
        trace, interventions, count = [], [], Counter()
        for gid, row in truth_rows.items():
            key, edges, v, pairs = geometry(row, a.outline_context)
            shifts = None
            ref = relations(row["messages"][-1]["content"][0]["text"])
            try:
                guesses = (
                    relations(predictions[gid]["text"])
                    if predictions is not None
                    else {}
                )
            except (KeyError, TypeError, ValueError):
                guesses = {}
            for k in sorted(k for k in pairs if borderline(v, k)):
                refs = tuple(edges[j] for j in k)
                (true,) = ref[refs]
                graph = guesses.get(refs, [])
                original = graph[0] if len(graph) == 1 else None
                obs = v[list(k)]
                raw = length_relation(*map(list, refs), *obs)
                if predictions is None:
                    original = raw
                updated = original
                item = {
                    "id": gid,
                    "edge_pair": list(map(list, refs)),
                    "true": true,
                    "original": original,
                    "observed": obs.tolist(),
                    "raw": raw,
                }
                fitted = models.get((key, k))
                if fitted:
                    model, radius, sizes = fitted
                    est = infer(model, v)
                    use = (
                        (radius <= 3)
                        & (np.abs(est - obs) > np.maximum(radius, 1.0))
                        & (est > 0)
                    )
                    if base is not None and use.any():
                        if shifts is None:
                            shifts = shape_shift(row, base, partners)
                        local = np.array([shifts[e] for e in refs])
                        item["panel_shift"] = local.tolist()
                        use &= np.sign(est - obs) * local > 1.0
                    corrected = np.where(use, est, obs)
                    estimate = length_relation(*map(list, refs), *corrected)
                    if use.any() and original is not None:
                        updated = estimate
                        if a.transition_agreement:
                            witnesses = (
                                independent_witnesses(
                                    row["geometry_text"], refs, use, est, regular
                                )
                                if a.test_unreplaced
                                else None
                            )
                            updated, sensitivity = stable_transition(
                                list(map(list, refs)),
                                obs,
                                corrected,
                                local,
                                use,
                                original,
                                a.transition_agreement,
                                witnesses,
                            )
                            if sensitivity is not None:
                                item["sensitivity"] = sensitivity
                    item.update(
                        estimate=est.tolist(),
                        radius=radius.tolist(),
                        replaced=use.tolist(),
                        training=sizes,
                    )
                    count["supported"] += 1
                item["updated"] = updated
                if agreed_promotion(original, updated, raw):
                    count["promotions"] += 1
                    count["promoted_true_gathers"] += int(true[0] == "gather")
                    count["promoted_non_gathers"] += int(true[0] != "gather")
                if (
                    original is not None
                    and updated is not None
                    and (original[0], updated[0]) == ("ease", "gather")
                ):
                    interventions.append(
                        {
                            "id": gid,
                            "edges": list(map(list, refs)),
                            "before": original,
                            "after": updated,
                        }
                    )
                count["total"] += 1
                for m, c in (
                    ("raw", raw),
                    ("original", original),
                    ("updated", updated),
                ):
                    count[m + "_match"] += int(grade(c, true))
                    if true[0] == "gather":
                        count[m + "_gather_miss"] += int(c is None or c[0] != "gather")
                    else:
                        count[m + "_false_gather"] += int(
                            c is not None and c[0] == "gather"
                        )
                count["changed"] += int(original != updated)
                count["gained"] += int(
                    grade(updated, true) and not grade(original, true)
                )
                count["lost"] += int(grade(original, true) and not grade(updated, true))
                trace.append(item)
        record_json(a.out / (name + ".json"), {"counts": dict(count), "seams": trace})
        record_json(a.out / (name + "_paired.json"), paired_changes(trace, truth_rows))
        record_json(
            a.out / (name + "_edits.json"),
            {
                "policy": (
                    "masked-length-ease-to-gather-v1"
                    if not a.transition_agreement
                    else a.transition_agreement + "-edge-agreement-v1"
                ),
                "changes": interventions,
            },
        )
        print(name, dict(count), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument(
        "--view",
        nargs=3,
        action="append",
        metavar=("NAME", "RECORDS", "PREDICTIONS"),
        required=True,
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--roster", type=Path)
    p.add_argument(
        "--test-unreplaced",
        action="store_true",
        help="Include the masked estimate as a sensitivity test for an unreplaced edge.",
    )
    p.add_argument(
        "--regular-witness",
        type=Path,
        help="Use a separately trained opposite-edge constraint where the panel topology supports it.",
    )
    p.add_argument(
        "--transition-agreement",
        choices=("replaced", "both"),
        help="Change a directed ease/gather type only if corroborating length combinations agree.",
    )
    p.add_argument(
        "--outline-context",
        action="store_true",
        help="Include endpoint chords of unstitched panel edges in the observed context.",
    )
    p.add_argument(
        "--calibrate-source",
        type=Path,
        action="append",
        default=[],
        help="Include matched corrupted training contexts when calibrating prediction errors.",
    )
    p.add_argument(
        "--robust-context",
        action="store_true",
        help="Fit a clean shape subspace and downweight inconsistent conditioning edges.",
    )
    p.add_argument("--prior", type=Path)
    p.add_argument("--pairs", type=Path)
    args = p.parse_args()
    if bool(args.prior) != bool(args.pairs):
        p.error("Supply the panel and sewn-neighbor priors together")
    if args.transition_agreement and not args.prior:
        p.error("Transition agreement requires the panel-shape proposals")
    if args.test_unreplaced and args.transition_agreement != "both":
        p.error("Testing the unreplaced edge requires two-sided agreement")
    if args.regular_witness and not args.test_unreplaced:
        p.error("A regular-panel witness requires testing the unreplaced edge")
    run(args)
