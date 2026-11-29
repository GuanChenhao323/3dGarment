"""Compare a single gather request with the same request plus one physical edge measurement."""

import argparse
import copy
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from calibrate_seam_residuals import training_bands
from compare_visible_repairs import full_prediction
from condition_gather_edit import dimension, response_targets
from paired_panel_prior import lookup, read_pairs
from panel_shape_prior import load_models
from panel_shape_prior import topology as panel_key
from prepare_recovered_drapes import record_json
from repair_with_seam_evidence import repair
from replay_fixed_fullness_edits import (
    controls,
    declared,
    distances,
    node,
    outlines,
    samples,
    topology,
)
from select_gather_measurement import conditioned_shift, edge_scores
from trace_sparse_repairs import by_id

from sewable.check import check_pattern
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.harvest.reinstantiate import harvest_design
from sewable.solver import SolverConfig, accepted, solve
from sewable.solver.accept import displacement_stats
from sewable.solver.edit import prepare_edit
from sewable.solver.solve import _degenerate_edges


def shape_initial(p, g, request, extra, long, priors, budget):
    q = p.copy()
    short = tuple(request["define"]["refs"][0])
    lengths = {short: request["value"]}
    if extra is not None:
        lengths[tuple(extra["define"]["refs"][0])] = extra["value"]
    for c in g.by_type("gather"):
        a, b = tuple(c.args["a"]), tuple(c.args["b"])
        if {a, b} == {short, long}:
            lengths[long] = lengths[short] * (
                c.args["r"] if long == a else 1 / c.args["r"]
            )
            break
    for name, panel in q.panels.items():
        if name not in priors:
            continue
        changes = {
            i: length - p.edge((name, i)).length()
            for (pn, i), length in lengths.items()
            if pn == name
        }
        if not changes:
            continue
        xy = p.panels[name].vertices
        scale = []
        for i in changes:
            a, b = panel.endpoints[i]
            chord = np.linalg.norm(xy[b] - xy[a])
            scale.append(panel.edges[i].length() / chord if chord > 1e-8 else 0)
        shift = conditioned_shift(
            xy, panel.endpoints, priors[name]["precision"], changes, scale
        )
        shift *= min(1, budget / max(1e-8, np.max(np.linalg.norm(shift, axis=1))))
        panel.vertices = xy + shift
        for e, (a, b) in zip(panel.edges, panel.endpoints, strict=True):
            if len(e.pts) <= 2:
                continue
            # The similarity map preserves every Bezier handle in the relative chord frame.
            v = xy[b] - xy[a]
            w = panel.vertices[b] - panel.vertices[a]
            if v @ v > 1e-10:
                rot = np.array(
                    [
                        [v @ w, v[0] * w[1] - v[1] * w[0]],
                        [v[1] * w[0] - v[0] * w[1], v @ w],
                    ]
                ) / (v @ v)
                e.pts[1:-1] = (np.asarray(e.pts[1:-1]) - xy[a]) @ rot + panel.vertices[
                    a
                ]
        panel.sync_edges()
    return q


def applied(
    p,
    g,
    oracle,
    request,
    extra,
    long=None,
    priors=None,
    baseline=None,
    slopes=None,
    adapt_ease=False,
    primary_slopes=None,
    regular_panels=(),
    diagnose=False,
):
    cfg = SolverConfig(max_move_mm=5.0, move_budget="fail")
    if extra is not None:
        # Keep exactly the movement budget associated with the primary request.
        _, g, _, _ = prepare_edit(p, g, extra, cfg)
    p, g, cfg, info = prepare_edit(p, g, request, cfg)
    changed = []
    if (slopes or regular_panels) and extra is not None:
        g, changed = response_targets(
            p,
            g,
            baseline,
            slopes,
            extra,
            tuple(request["define"]["refs"][0]),
            long,
            adapt_ease,
            primary_slopes=primary_slopes,
            primary_length=request["value"],
            regular_panels=regular_panels,
        )
    used = False
    if priors is not None:
        q = shape_initial(p, g, request, extra, long, priors, cfg.max_move_mm)
        candidate = solve(q, g, cfg)
        asked = [request] if extra is None else [request, extra]
        used = (
            accepted(candidate)
            and not _degenerate_edges(candidate.pattern, cfg.min_edge_mm, p)
            and displacement_stats(candidate, original=p)["max_mm"]
            <= cfg.max_move_mm + 1e-6
            and all(
                abs(
                    candidate.pattern.edge(tuple(d["define"]["refs"][0])).length()
                    - d["value"]
                )
                <= 0.1
                for d in asked
            )
        )
    r = candidate if used else solve(p, g, cfg)
    chosen = r.pattern if accepted(r) else p
    checks = check_pattern(chosen, oracle).to_json()["summary"]
    return chosen, {
        "accepted": bool(accepted(r)),
        **(
            {
                "solver_reason": r.reason,
                "exceeded_move_budget": bool(r.exceeded_move_budget),
                "unsolvable": list(r.unsolvable),
            }
            if diagnose
            else {}
        ),
        "shape_initialization_used": bool(used),
        "budget_mm": info["budget_mm"],
        **({"adapted_ease": changed} if slopes and extra is not None else {}),
        "checks": all(
            checks[t]["status"] in ("pass", "warn") for t in ("T0", "T1", "T2")
        ),
    }


def source_variants(x, dataset, *, include_graphs=False):
    batch, shape, sid = x["id"].split("__")
    root = dataset / batch / shape / sid
    design = yaml.safe_load((root / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    bp = root / (sid + "_body_measurements.yaml")
    knobs = dict(controls(design, yaml.safe_load(bp.read_text())["body"]))
    body = BodyParameters(str(bp))
    ref = load_garmentcode(root / (sid + "_specification.json"))
    target = x["request"]
    short, long = map(tuple, (target["short"], target["long"]))
    variants = {}
    for s in x["solutions"]:
        pair = []
        paths = [name.split(".") for name in s["controls"].split(" + ")]
        for i, values in enumerate(s["normalized_controls"]):
            d, b = copy.deepcopy(design), copy.deepcopy(body)
            for path, u in zip(paths, values, strict=True):
                val, scale, _, _ = knobs[tuple(path)]
                if path[0] == "body":
                    b.params[path[1]] = val + scale * u
                else:
                    node(d, path[1:])["v"] = val + scale * u
            if any(path[0] == "body" for path in paths):
                b.eval_dependencies()
            p, g = harvest_design(d, b, name=sid, fill_uncovered=False)
            ratio = declared(g, short, long)
            if (
                topology(p) != topology(ref)
                or ratio is None
                or abs(ratio - s["factors"][i]) > 1e-8
                or abs(p.edge(short).length() - s["short_lengths_mm"][i]) > 1e-5
            ):
                raise ValueError("Source intervention replay differs")
            pair.append((p, g) if include_graphs else p)
        variants[s["controls"]] = pair
    return variants


def decode(graph, geom):
    p, g, issues = text_to_pattern(graph, geometry_text=geom)
    if schema_violations(issues):
        raise ValueError("Invalid graph or geometry")
    return p, g


def evaluate(
    x,
    records,
    model,
    prior,
    bands,
    dataset,
    policy,
    transferred=None,
    shape=False,
    deployed=None,
    response_slopes=None,
    adapt_ease=False,
    revised_model_factors=False,
    primary_slopes=None,
    regular_panels=(),
    repair_prediction=None,
):
    sparse, clean, pred = records
    target = x["request"]
    short, long = map(tuple, (target["short"], target["long"]))
    ref_graph = clean["messages"][-1]["content"][0]["text"]
    if sparse["messages"][-1] != clean["messages"][-1]:
        raise ValueError("Clean and sparse references differ")
    geom = sparse["geometry_text"]
    obj = json.loads(geom)
    panel_priors = (
        {p["name"]: model[panel_key(p)] for p in obj["panels"] if panel_key(p) in model}
        if shape
        else None
    )
    raw, oracle = decode(ref_graph, geom)
    ref, truth = decode(ref_graph, clean["geometry_text"])
    # Choose the additional dimension on the provided damaged pattern before reading edited answers.
    edges = sorted(
        (name, i)
        for name, p in raw.panels.items()
        for i in range(len(p.edges))
        if (name, i) not in (short, long)
    )
    adjacent = [k for k in edges if k[0] in (short[0], long[0])]
    query = max(adjacent, key=lambda e: raw.edge(e).length())
    scores = {}
    if policy == "transferred" and transferred is not None:
        query = tuple(transferred)
        if query not in edges:
            raise ValueError("Transferred measurement does not exist in this pattern")
    if policy in ("conditional", "connected"):
        names = {short[0], long[0]}
        if policy == "connected":
            names |= {
                other[0]
                for s in raw.stitches
                for end, other in ((s.a, s.b), (s.b, s.a))
                if end[0] in (short[0], long[0])
            }
        for panel in obj["panels"]:
            name = panel["name"]
            key = panel_key(panel)
            if name not in names or key not in model:
                continue
            pp = raw.panels[name]
            known = [e for target_name, e in (short, long) if target_name == name]
            values = edge_scores(
                pp.vertices, pp.endpoints, model[key]["precision"], known
            )
            scores.update(
                {(name, i): v for i, v in enumerate(values) if (name, i) in edges}
            )
        if scores:
            query = max(sorted(scores), key=scores.get)
    variants = source_variants(x, dataset)
    keys = list(variants)
    extras = {
        k: [int(np.floor(p.edge(query).length() + 0.5)) for p in pair]
        for k, pair in variants.items()
    }
    separation = []
    for a, b in combinations(keys, 2):
        diff = {
            edge: abs(
                variants[a][1].edge(edge).length() - variants[b][1].edge(edge).length()
            )
            for edge in edges
        }
        best = max(diff, key=diff.get)
        separation.append(
            {
                "controls": [a, b],
                "chosen_difference_mm": diff[query],
                "adjacent_best_difference_mm": max(diff[e] for e in adjacent),
                "global_best_difference_mm": diff[best],
                "global_best_edge": best,
            }
        )
    sizes = [4 * len(ref.panels[n].edges) for n in sorted(ref.panels)]
    arms = {"reference": (ref, truth)}
    attributed, _ = lookup(obj, model, prior, "attributed")
    for rule in ("model", "length"):
        p, g = decode(json.dumps(full_prediction(pred, obj["stitches"], rule)), geom)
        start, _ = repair(
            geom,
            pred if repair_prediction is None else repair_prediction,
            rule,
            attributed,
            bands,
        )
        arms["attributed" if rule == "model" else "length"] = (start, g)
    results = {}
    for method, (p, g) in arms.items():
        cache = {}
        for k, src in variants.items():
            solution = next(s for s in x["solutions"] if s["controls"] == k)
            for multiple in (False, True):
                ys = []
                meta = []
                for i, delta in enumerate((0, 5)):
                    extra = extras[k][i] if multiple else None
                    key = delta, extra
                    if key not in cache:
                        ask = dimension(
                            "experiment_short_gather_edge",
                            short,
                            target["input_short_mm"] + delta,
                        )
                        q, info = applied(
                            p,
                            g,
                            oracle,
                            ask,
                            dimension("additional_edge_measurement", query, extra)
                            if multiple
                            else None,
                            long,
                            panel_priors,
                            cache[(delta, None)][2]
                            if multiple and response_slopes
                            else None,
                            response_slopes,
                            adapt_ease,
                            primary_slopes,
                            regular_panels,
                        )
                        info.update(
                            short_error_mm=abs(q.edge(short).length() - ask["value"]),
                            long_mm=q.edge(long).length(),
                            second_error_mm=abs(q.edge(query).length() - extra)
                            if multiple
                            else None,
                        )
                        cache[key] = samples(q), info, q
                    y, info, pattern = cache[key]
                    if deployed is not None and delta == 5:
                        deployed[method, k, multiple] = pattern
                    ys.append(y)
                    meta.append(info)
                a, b = [samples(q) for q in src]
                final = outlines(ys[1], b, sizes)
                response = distances(ys[1] - ys[0], b - a)
                if (
                    not multiple
                    and not (method == "attributed" and revised_model_factors)
                    and not shape
                    and max(
                        abs(
                            final["mae_mm"]
                            - solution["errors"][method]["final"]["mae_mm"]
                        ),
                        abs(
                            response["mae_mm"]
                            - solution["errors"][method]["response"]["mae_mm"]
                        ),
                    )
                    > 1e-5
                ):
                    raise ValueError(
                        "Single-dimension replay differs from archived pattern"
                    )
                partner_error = abs(
                    (meta[1]["long_mm"] - meta[0]["long_mm"]) / target["factor"] - 5
                )
                passed = (
                    all(
                        m["accepted"]
                        and m["checks"]
                        and m["short_error_mm"] <= 0.1
                        and (not multiple or m["second_error_mm"] <= 0.1)
                        for m in meta
                    )
                    and partner_error <= 1
                )
                results.setdefault(k, {}).setdefault(method, {})[
                    "two" if multiple else "one"
                ] = {
                    "final": final,
                    "response": response,
                    "trials": meta,
                    "partner_response_error_mm": partner_error,
                    "passed": bool(passed),
                }
    return {
        "id": x["id"],
        "selected_edge": query,
        "query_policy": policy,
        "scored_edges": len(scores),
        "rounded_requests_mm": extras,
        "pairwise_observability": separation,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "native",
        "ids",
        "sparse",
        "clean",
        "predictions",
        "prior",
        "partner-prior",
        "bands",
        "dataset",
        "out",
    ):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument(
        "--query",
        choices=("longest", "conditional", "connected", "transferred"),
        default="longest",
    )
    p.add_argument("--training-queries", type=Path)
    p.add_argument("--shape-initialization", action="store_true")
    a = p.parse_args()
    if (a.query == "transferred") != bool(a.training_queries):
        p.error("Transferred dimensions require the donor study")
    a.out.mkdir(parents=True, exist_ok=True)
    records = [by_id(path, 500) for path in (a.sparse, a.clean, a.predictions)]
    base = load_models(a.prior)["conditional"]
    prior = read_pairs(a.partner_prior)
    bands = training_bands(a.bands, "keyed")
    for gid in a.ids.read_text().splitlines():
        path = a.out / (gid.split("__")[-1] + ".json")
        x = json.loads((a.native / path.name).read_text())
        if x["id"] != gid:
            raise ValueError("Mismatched source study")
        if path.exists():
            prior_row = json.loads(path.read_text())
            if (
                prior_row["id"] != gid
                or prior_row.get("query_policy", "longest") != a.query
                or prior_row.get("shape_initialization", False)
                != a.shape_initialization
            ):
                raise ValueError("Output roster differs")
            continue
        if x["solutions"]:
            k = gid + ":geo2con"
            triple = [records[0][k], records[1][k], records[2][k]["text"]]
            transferred = None
            if a.training_queries:
                request = json.loads((a.training_queries / path.name).read_text())
                if request["id"] != gid:
                    raise ValueError("Different donor-query roster")
                transferred = request["selected_edge"]
            row = evaluate(
                x,
                triple,
                base,
                prior,
                bands,
                a.dataset,
                a.query,
                transferred,
                a.shape_initialization,
            )
            if a.training_queries:
                row["has_training_query"] = transferred is not None
        else:
            row = {
                "id": gid,
                "unavailable": x.get("unavailable", "No matched source edit"),
            }
        row["query_policy"] = a.query
        row["shape_initialization"] = a.shape_initialization
        record_json(path, row)
        print(gid, len(row.get("results", {})), flush=True)
