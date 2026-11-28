"""Test restoration from an observed sewn neighbor with topology- and sample-matched controls."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from panel_shape_prior import gaussian, load_models, proposal, restore, signal, topology
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def neighbors(geom):
    panels = {p["name"]: p for p in geom["panels"]}
    counts = defaultdict(Counter)
    for a, b, *_ in geom["stitches"]:
        i, j = a[0], b[0]
        if i != j:
            counts[i][j] += 1
            counts[j][i] += 1
    for name, options in counts.items():
        mate = min(options, key=lambda k: (-options[k], k))
        p, q = panels[name], panels[mate]
        yield (topology(p), topology(q)), p, q


def opposite_panels(geometry):
    panels = {p["name"]: p for p in geometry["panels"]}
    swap = {"left": "right", "right": "left", "l": "r", "r": "l"}
    for name, panel in panels.items():
        parts = name.split("_")
        if sum(part in swap for part in parts) != 1:
            continue
        mate = panels.get("_".join(swap.get(part, part) for part in parts))
        if mate is not None:
            yield (topology(panel), topology(mate)), panel, mate


def regress(x, z, xc, zc, shuffled):
    if shuffled:
        z = np.random.default_rng(0).permutation(z)
    center = z.mean(axis=0)
    z = z - center
    cross = z.T @ (x - x.mean(axis=0))
    weights = np.linalg.solve(z.T @ z + (len(x) - 1) * 0.25 * np.eye(z.shape[1]), cross)
    model = gaussian(x - z @ weights, xc - (zc - center) @ weights, "conditional")
    return {**model, "center": center, "weights": weights}


def fit(a):
    forbidden = {r["design_id"] for r in by_id(a.validation, 500).values()}
    groups = [defaultdict(list), defaultdict(list)]
    seen = set()
    choose = opposite_panels if a.partner == "opposite" else neighbors
    with a.train.open() as stream:
        for r in map(json.loads, islice(stream, 16000)):
            gid = r["design_id"]
            if (
                r["split"] != "train"
                or gid in forbidden
                or r["meta"].get("perturb_geometry")
            ):
                raise ValueError("Expected disjoint clean train designs")
            if gid in seen or "__default_body__" not in r["id"]:
                continue
            seen.add(gid)
            fold = (
                int.from_bytes(hashlib.sha256(gid.encode()).digest()[:4], "big") % 5
                == 0
            )
            for key, p, q in choose(json.loads(r["geometry_text"])):
                bucket = groups[fold][key]
                if len(bucket) < (320 if fold else 1280):
                    bucket.append((np.ravel(p["verts"]), np.ravel(q["verts"])))
    desc, values = [], {}
    for key, rows in sorted(groups[0].items()):
        cal = groups[1].get(key, [])
        if (
            len(rows) < max(50, 2 * (len(rows[0][0]) + len(rows[0][1])))
            or len(cal) < 32
        ):
            continue
        x, z = [np.array(v) for v in zip(*rows, strict=True)]
        xc, zc = [np.array(v) for v in zip(*cal, strict=True)]
        models = {
            "own": gaussian(x, xc, "conditional"),
            "sewn": regress(x, z, xc, zc, False),
            "shuffled": regress(x, z, xc, zc, True),
        }
        for method, model in models.items():
            for prop, value in model.items():
                values[f"{len(desc)}/{method}/{prop}"] = value
        desc.append({"key": key, "fit": len(x), "cal": len(xc)})
    if not desc:
        raise ValueError("No supported groups")
    metadata = {"groups": desc, "designs": len(seen)}
    if a.partner == "opposite":
        metadata["partner"] = "opposite"
    with a.out.open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(metadata), **values)
    print("designs", len(seen), "pair groups", len(desc), flush=True)


def read_pairs(path):
    with np.load(path, allow_pickle=False) as src:
        groups = json.loads(str(src["metadata"]))["groups"]
        result = {tuple(g["key"]): defaultdict(dict) for g in groups}
        for name in src.files:
            if name != "metadata":
                idx, method, prop = name.split("/")
                result[tuple(groups[int(idx)]["key"])][method][prop] = src[name]
    return result


def conditioned(model, context):
    shift = (np.ravel(context) - model["center"]) @ model["weights"]
    return {**model, "mean": model["mean"] + shift}


def opposite_lookup(geometry, base, fitted, pairs, method):
    """Use the opposite side when supported and its independent shape is less anomalous."""
    models = dict(fitted)
    for key, panel, mate in opposite_panels(geometry):
        if key not in pairs or not all(k in base for k in key):
            continue
        scores = []
        for k, p in zip(key, (panel, mate)):
            gains, _ = signal(np.ravel(p["verts"]), base[k])
            scores.append(float(gains.max() / base[k]["threshold"]))
        if scores[0] >= scores[1]:
            models[key[0]] = conditioned(pairs[key][method], mate["verts"])
    return models


def lookup(geometry, base, pairs, method):
    models = dict(base)
    partners = {}
    anomaly = {}
    if method == "attributed":
        for p in geometry["panels"]:
            prior = base.get(topology(p))
            if prior is not None:
                gains, _ = signal(np.ravel(p["verts"]), prior)
                anomaly[p["name"]] = float(gains.max() / prior["threshold"])
    for key, p, q in neighbors(geometry):
        if key in pairs:
            use = "sewn" if method in ("cleaned", "attributed") else method
            if method == "attributed" and (
                p["name"] not in anomaly
                or q["name"] not in anomaly
                or anomaly[q["name"]] > anomaly[p["name"]]
            ):
                use = "own"
            model = pairs[key][use]
            if use != "own":
                context = q["verts"]
                if method == "cleaned" and key[1] in base:
                    context = restore(q, base[key[1]])
                model = conditioned(model, context)
            models[key[0]] = model
            partners[p["name"]] = q["name"]
    return models, partners


def evaluate(a):
    base = load_models(a.base)["conditional"]
    pairs = read_pairs(a.pairs)
    refs, rows = by_id(a.clean, 500), by_id(a.records, 500)
    if len(rows) != 500 or list(rows) != list(refs):
        raise ValueError("Mismatched 500-garment cohort")
    with a.out.open("x", buffering=1) as f:
        for gid in list(rows)[a.offset : a.offset + a.limit]:
            raw, clean = rows[gid], refs[gid]
            if raw["messages"][-1] != clean["messages"][-1]:
                raise ValueError("Reference declarations differ")
            target = clean["messages"][-1]["content"][0]["text"]
            p, graph, issues = text_to_pattern(
                target, geometry_text=raw["geometry_text"]
            )
            ref, _, other = text_to_pattern(
                target, geometry_text=clean["geometry_text"]
            )
            if schema_violations(issues + other):
                raise ValueError("Reference geometry decode failed")
            geom, before = json.loads(raw["geometry_text"]), samples(p)
            row = {"id": gid, "raw": score(p, ref, before, graph), "methods": {}}
            methods = (
                ("cleaned", "attributed")
                if a.context_audit
                else ("base", "own", "shuffled", "sewn")
            )
            for method in methods:
                models, partners = (
                    (base, {})
                    if method == "base"
                    else lookup(geom, base, pairs, method)
                )
                q, stats = proposal(p, geom, models)
                events = Counter()
                for name, panel in p.panels.items():
                    previous = np.linalg.norm(
                        panel.vertices - ref.panels[name].vertices, axis=1
                    )
                    after = np.linalg.norm(
                        q.panels[name].vertices - ref.panels[name].vertices, axis=1
                    )
                    moved = (
                        np.linalg.norm(q.panels[name].vertices - panel.vertices, axis=1)
                        > 1e-6
                    )
                    events["moved_clean"] += int(np.sum(moved & (previous <= 1e-6)))
                    events["moved_damaged"] += int(np.sum(moved & (previous > 1e-6)))
                    events["improved_damaged"] += int(np.sum(after < previous - 1e-6))
                    if name in partners:
                        mate = partners[name]
                        if np.any(
                            np.linalg.norm(
                                p.panels[mate].vertices - ref.panels[mate].vertices,
                                axis=1,
                            )
                            > 1e-6
                        ):
                            events["moved_clean_with_damaged_partner"] += int(
                                np.sum(moved & (previous <= 1e-6))
                            )
                row["methods"][method] = {
                    **score(q, ref, before, graph),
                    **stats,
                    "used_partners": len(partners),
                    "events": events,
                }
            print(json.dumps(row), file=f)


def summarize(a):
    twins = [by_id(a.study / f"{view}_488.jsonl") for view in ("len", "sparse")]
    if len(twins[0]) != 488 or list(twins[0]) != list(twins[1]):
        raise ValueError("Expected 488 matched post-pilot designs")
    for view, data in zip(("len", "sparse"), twins, strict=True):
        archived = by_id(a.original / (view + "_postpilot.jsonl"))
        if list(archived) != list(data):
            raise ValueError("Archived reference cohort differs")
        for gid, r in data.items():
            b = archived[gid]
            if r["raw"] != b["raw"] or any(
                r["methods"]["base"][k] != v for k, v in b["conditional"].items()
            ):
                raise ValueError(f"Original panel policy differs on {gid}")
    if a.audit:
        for view, data in zip(("len", "sparse"), twins, strict=True):
            more = by_id(a.study / (view + "_audit488.jsonl"))
            if list(more) != list(data):
                raise ValueError("Audit views differ")
            for gid, r in data.items():
                if more[gid]["raw"] != r["raw"]:
                    raise ValueError("Audit raw geometry differs")
                r["methods"].update(more[gid]["methods"])
    twins = [dict(list(rows.items())[a.start :]) for rows in twins]
    n = len(twins[0])
    result, metrics = {}, {}
    for method in next(iter(twins[0].values()))["methods"]:
        rows = [[r["methods"][method] for r in data.values()] for data in twins]
        clean, sparse = rows
        unchanged = np.array([r["moved_vertices"] == 0 for r in clean])
        passed = np.array([r["checks_pass"] for r in sparse])
        errors = np.array([r["mae_mm"] for r in sparse])
        improved = (
            errors < np.array([r["raw"]["mae_mm"] for r in twins[1].values()]) - 1e-6
        )
        metrics[method] = {
            "sparse_mae_mm": errors,
            "strict_twin": (unchanged & improved & passed).astype(float),
        }
        counts = Counter()
        for r in sparse:
            counts.update(r["events"])
        result[method] = {
            "clean_unchanged": int(unchanged.sum()),
            "sparse_pass": int(passed.sum()),
            "sparse_mae_mm": float(errors.mean()),
            "strict_twin": int(metrics[method]["strict_twin"].sum()),
            "covered_panel_instances": sum(r["used_partners"] for r in sparse),
            "sparse_moves": counts,
        }
    draws = np.random.default_rng(0).integers(n, size=(5000, n))
    comparisons = {}
    for alt in (k for k in metrics if k != a.method):
        comp = {}
        for k, v in metrics[a.method].items():
            delta = v - metrics[alt][k]
            comp[k] = {
                "mean": float(delta.mean()),
                "ci95": np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
                "higher": int((delta > 1e-6).sum()),
                "lower": int((delta < -1e-6).sum()),
            }
        comparisons[alt] = comp
    with a.out.open("x") as f:
        json.dump(
            {
                "n": n,
                "start": a.start,
                "methods": result,
                "method": a.method,
                "method_minus_control": comparisons,
            },
            f,
            indent=2,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, fields in (
        ("fit", ("train", "validation", "out")),
        ("summarize", ("study", "original", "out")),
        ("evaluate", ("records", "clean", "base", "pairs", "out")),
    ):
        p = sub.add_parser(action)
        for field in fields:
            p.add_argument("--" + field, type=Path, required=True)
        if action == "fit":
            p.add_argument("--partner", choices=("sewn", "opposite"), default="sewn")
        if action == "evaluate":
            p.add_argument("--offset", type=int, default=0)
            p.add_argument("--limit", type=int, default=12)
            p.add_argument("--context-audit", action="store_true")
        if action == "summarize":
            p.add_argument("--audit", action="store_true")
            p.add_argument("--start", type=int, default=0)
            p.add_argument(
                "--method", choices=("sewn", "attributed", "cleaned"), default="sewn"
            )
    a = parser.parse_args()
    if a.action == "fit":
        fit(a)
    elif a.action == "summarize":
        if not 0 <= a.start < 488 or a.method != "sewn" and not a.audit:
            parser.error(
                "Expected a nonempty post-pilot range and the matching audit arms"
            )
        summarize(a)
    elif a.offset >= 0 and a.limit > 0 and a.offset + a.limit <= 500:
        evaluate(a)
    else:
        parser.error("Expected a valid range within 500")


if __name__ == "__main__":
    main()
