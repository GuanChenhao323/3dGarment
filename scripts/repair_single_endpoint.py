"""Compare one-endpoint sewing corrections with symmetric and minimum-motion controls."""

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import bounded_step, features, load, residuals
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples
from sewable.check.seamline import seam_line_residual
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def candidate(edge, endpoint, change, cap):
    """Move a single endpoint along its chord toward the requested sewing length."""
    e = copy.deepcopy(edge)
    xy = e.pts[endpoint].copy()
    direction = xy - e.pts[-1 if endpoint == 0 else 0]
    norm = np.linalg.norm(direction)
    if norm < 1e-7 or abs(change) < 1e-7:
        return None
    direction /= norm
    length = edge.length()
    trial = min(0.1, norm / 4)
    e.pts[endpoint] = xy + trial * direction
    rate = (e.length() - length) / trial
    if not np.isfinite(rate) or abs(rate) < 1e-5:
        return None
    step = np.clip(change / rate, max(-cap, -0.9 * norm), cap)
    best = None
    remaining = abs(change)
    for scale in (1.0, 0.5, 0.25):
        delta = step * scale * direction
        e.pts[endpoint] = xy + delta
        err = abs(e.length() - length - change)
        if err < remaining:
            remaining, best = err, delta
    return best


def choices(raw, geo, labels, models, cap, with_keys=False, *, decoded_gate=False):
    field = {}
    for name, key, xy, x, n in features(geo, {}):
        field[name] = (
            bounded_step(x[:n], models[key]["geometry"])
            if key in models
            else np.zeros_like(xy)
        )
    out = []
    for a, b, _, la, lb in geo["stitches"]:
        cs = labels.get(pair(a, b), [])
        if len(cs) != 1:
            continue
        c = cs[0]
        if a != c[1]:
            a, b, la, lb = b, a, lb, la
        if decoded_gate:
            la, lb = (raw.edge(tuple(ref)).length() for ref in (a, b))
        if seam_line_residual(c[0], la, lb, c[3] if len(c) > 3 else None) <= 3:
            continue
        edges = [raw.edge(tuple(ref)) for ref in (a, b)]
        changes = residuals(c, a, *[e.length() for e in edges])
        options = []
        for (name, idx), edge, change in zip((a, b), edges, changes, strict=True):
            ends = raw.panels[name].endpoints[idx]
            for tip, vertex in zip((0, -1), ends, strict=True):
                delta = candidate(edge, tip, change, cap)
                if delta is None:
                    continue
                mag = float(np.linalg.norm(delta))
                if mag <= 1e-8:
                    continue
                alignment = float(field[name][vertex] @ delta / mag)
                options.append((name, vertex, tip, delta, mag, alignment))
        if options:
            out.append((pair(a, b), options) if with_keys else options)
    return out


def propose(raw, options, policy):
    moves = defaultdict(list)
    for all_sides in options:
        sides = (
            all_sides
            if policy in ("either", "either_positive")
            else [s for s in all_sides if s[2] == -1]
        )
        if not sides:
            continue
        if policy == "split":
            chosen = sides
        elif policy == "minimum":
            chosen = [min(sides, key=lambda s: s[4])]
        else:
            best = max(sides, key=lambda s: s[5])
            chosen = (
                [best]
                if policy not in ("positive", "either_positive") or best[5] > 0
                else []
            )
        for name, vertex, _, delta, _, _ in chosen:
            moves[name, vertex].append(delta / len(chosen))
    q = raw.copy()
    touched = set()
    for (name, vertex), values in moves.items():
        q.panels[name].vertices[vertex] += np.mean(values, axis=0)
        touched.add(name)
    for name in touched:
        q.panels[name].sync_edges()
    bad = bool(_degenerate_edges(q, SolverConfig().min_edge_mm, raw))
    return (raw if bad else q), bad


def guarded_proposal(raw, options, labels, positive):
    q = raw.copy()
    relations_by_vertex = defaultdict(set)
    declarations = {}
    for s in q.stitches:
        k = pair(s.a, s.b)
        if len(labels.get(k, [])) != 1:
            continue
        declarations[k] = labels[k][0]
        for name, index in k:
            for vertex in q.panels[name].endpoints[index]:
                relations_by_vertex[name, vertex].add(k)

    def residual(k):
        c = declarations[k]
        return seam_line_residual(
            c[0],
            q.edge(tuple(c[1])).length(),
            q.edge(tuple(c[2])).length(),
            c[3] if len(c) > 3 else None,
        )

    used = set()
    min_edge = SolverConfig().min_edge_mm
    for target, sides in sorted(options, key=lambda item: -max(s[5] for s in item[1])):
        if residual(target) <= 3:
            continue
        for name, vertex, _, delta, _, alignment in sorted(sides, key=lambda s: -s[5]):
            if positive and alignment <= 0:
                break
            if (name, vertex) in used:
                continue
            incident = relations_by_vertex[name, vertex]
            before = {k: residual(k) for k in incident}
            panel = q.panels[name]
            edges = [
                e
                for e, ends in zip(panel.edges, panel.endpoints, strict=True)
                if vertex in ends
            ]
            stable = [e for e in edges if e.length() >= min_edge]
            start = panel.vertices[vertex].copy()
            panel.vertices[vertex] = start + delta
            panel.sync_edges()
            after = {k: residual(k) for k in incident}
            better = after[target] < before[target] - 1e-6
            intact = all(after[k] <= 3 + 1e-8 for k in incident if before[k] <= 3)
            no_worse = (
                sum(max(0, v - 3) for v in after.values())
                <= sum(max(0, v - 3) for v in before.values()) + 1e-8
            )
            if (
                better
                and intact
                and no_worse
                and all(e.length() >= min_edge for e in stable)
            ):
                used.add((name, vertex))
                break
            panel.vertices[vertex] = start
            panel.sync_edges()
    if _degenerate_edges(q, min_edge, raw):
        raise ValueError("Local endpoint checks missed a newly degenerate edge")
    return q, False


def evaluate(d, c, text, models, estimator="generator", guarded=False):
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    target = c["messages"][-1]["content"][0]["text"]
    if d["messages"][-1] != c["messages"][-1]:
        raise ValueError("Mismatched construction programs")
    raw, graph = decode(target, d["geometry_text"])
    clean, _ = decode(target, c["geometry_text"])
    baseline, _ = valid_seams(raw, graph)
    correct, _ = valid_seams(clean, graph)
    labels = relations(target)
    broken = {
        k: {
            p
            for p in correct - baseline
            if len(labels.get(p, [])) == 1 and labels[p][0][0] == k
        }
        for k in ("gather", "seam_equal")
    }
    truth, start = samples(clean), samples(raw)
    unchanged = np.linalg.norm(truth - start, axis=1) <= 1e-6
    geo = json.loads(d["geometry_text"])
    length = {
        pair(a, b): [length_relation(a, b, la, lb)]
        for a, b, _, la, lb in geo["stitches"]
    }
    arms = {}
    sources = [(estimator, relations(text)), ("program", labels)]
    if estimator == "generator":
        sources.append(("length", length))
    for source, declarations in sources:
        opts = choices(raw, geo, declarations, models, 10, with_keys=guarded)
        policies = (
            ("split", "minimum", "prior", "positive", "either")
            if source == "generator"
            else ("prior", "either") if estimator != "generator" else ("prior",)
        )
        if guarded:
            policies = (
                ("either", "either_positive", "guarded", "guarded_positive")
                if source == estimator
                else ("guarded_positive",)
            )
        for policy in policies:
            if policy.startswith("guarded"):
                q, fallback = guarded_proposal(
                    raw, opts, declarations, policy == "guarded_positive"
                )
            else:
                q, fallback = propose(
                    raw, [s for _, s in opts] if guarded else opts, policy
                )
            valid, _ = valid_seams(q, graph)
            err = np.linalg.norm(samples(q) - truth, axis=1)
            arms[source + "_" + policy] = {
                "mae": float(err.mean()),
                "fallback": fallback,
                "lost": len(baseline - valid),
                "lost_valid_on_clean_and_raw": len((baseline & correct) - valid),
                "untouched_over_1mm": int((err[unchanged] > 1).sum()),
                "recovered": {k: len(v & valid) for k, v in broken.items()},
            }
    return {
        "id": d["id"],
        "broken": {k: len(v) for k, v in broken.items()},
        "arms": arms,
    }


def run(a):
    parent = json.loads((a.support / "protocol.json").read_text())
    full = set(json.loads(a.roster.read_text())["ids"])
    clean, damaged, preds = (
        selected_rows(f, None, full) for f in (a.clean, a.damaged, a.predictions)
    )
    pred_digest = hashlib.sha256(
        json.dumps([(k, r["text"]) for k, r in sorted(preds.items())]).encode()
    ).hexdigest()
    if (
        pred_digest != parent["predictions"][a.estimator]
        or view_identity(clean) != parent["clean"]
        or view_identity(damaged) != parent["damage"]
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != parent["weights"]
    ):
        raise ValueError("Inputs differ from matched displacement archive")
    models, _ = load(a.weights)
    ids = sorted(parent["ids"], key=lambda i: hashlib.sha256(i.encode()).digest())
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "ids": ids,
            "weights": parent["weights"],
            "clean": parent["clean"],
            "damage": parent["damage"],
            "predictions": pred_digest,
            "estimator": a.estimator,
            "guarded": a.guarded,
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cap_mm": 10,
        },
    )
    for rid in ids[: a.limit]:
        f = a.out / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
        if not f.exists():
            record_json(
                f,
                evaluate(
                    damaged[rid],
                    clean[rid],
                    preds[rid]["text"],
                    models,
                    a.estimator,
                    a.guarded,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "damaged", "predictions", "roster", "support", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--guarded", action="store_true")
    p.add_argument(
        "--estimator",
        choices=["generator", "named_edges", "anonymous"],
        default="generator",
    )
    run(p.parse_args())
