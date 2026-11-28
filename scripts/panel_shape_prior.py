"""Learn within-panel vertex dependencies on clean training designs and propose sparse repairs."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern

METHODS = ("conditional", "marginal", "translation_free")


def topology(panel):
    vertices = len(panel["verts"])
    ep = panel.get("ep", [(i, (i + 1) % vertices) for i in range(vertices)])
    return json.dumps(
        [panel["name"], vertices, ep, [e[0] for e in panel["edges"]]],
        separators=(",", ":"),
    )


def signal(x, model):
    gradient = ((x - model["mean"]) @ model["precision"]).reshape(*x.shape[:-1], -1, 2)
    move = -np.einsum("vij,...vj->...vi", model["conditional"], gradient)
    gain = -np.sum(move * gradient, axis=-1)
    return gain, move


def gaussian(fit_rows, calibration, method):
    x = np.array(fit_rows)
    covariance = np.cov(x, rowvar=False) + np.eye(x.shape[1]) * 0.25
    n = x.shape[1] // 2
    if method == "marginal":
        # Keep the full within-vertex x/y covariance in this control.
        pairs = np.arange(x.shape[1]) // 2
        covariance[pairs[:, None] != pairs[None, :]] = 0
    precision = np.linalg.inv(covariance)
    if method == "translation_free":
        # Minimize the quadratic shape energy over both unknown panel translations.
        translation = np.tile(np.eye(2), (n, 1))
        coupling = precision @ translation
        precision -= coupling @ np.linalg.solve(translation.T @ coupling, coupling.T)
        precision = (precision + precision.T) / 2
    blocks = np.stack(
        [precision[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] for i in range(n)]
    )
    model = {
        "mean": x.mean(axis=0),
        "precision": precision,
        "conditional": np.linalg.inv(blocks),
    }
    values, _ = signal(np.array(calibration), model)
    model["threshold"] = max(
        9.21, float(np.quantile(values.max(axis=1), 0.99, method="higher"))
    )
    return model


def train(args):
    held_out = {r["design_id"] for r in by_id(args.validation, 500).values()}
    fit, cal = defaultdict(list), defaultdict(list)
    seen = set()
    with args.train.open() as f:
        for row in map(json.loads, islice(f, args.train_limit)):
            if (
                row["split"] != "train"
                or row["design_id"] in held_out
                or row["meta"].get("perturb_geometry")
            ):
                raise ValueError(
                    "Expected clean training data disjoint from validation"
                )
            design = row["design_id"]
            if design in seen or "__default_body__" not in row["id"]:
                continue
            seen.add(design)
            calibration = (
                int.from_bytes(hashlib.sha256(design.encode()).digest()[:4], "big") % 5
                == 0
            )
            target = cal if calibration else fit
            for panel in json.loads(row["geometry_text"])["panels"]:
                group = target[topology(panel)]
                if len(group) < (320 if calibration else 1280):
                    group.append(np.asarray(panel["verts"], dtype=float).ravel())
    arrays, groups = {}, []
    for key in sorted(fit):
        if len(fit[key]) < max(50, 2 * len(fit[key][0])) or len(cal[key]) < 32:
            continue
        index = len(groups)
        groups.append(
            {"key": key, "train": len(fit[key]), "calibration": len(cal[key])}
        )
        for method in METHODS:
            values = gaussian(fit[key], cal[key], method)
            arrays.update({f"{index}/{method}/{k}": v for k, v in values.items()})
    if not groups:
        raise ValueError("Insufficient distinct training designs for calibration")
    metadata = {
        "groups": groups,
        "distinct": len(seen),
        "train_limit": args.train_limit,
        "methods": METHODS,
    }
    with args.out.open("xb") as output:
        np.savez_compressed(output, metadata=json.dumps(metadata), **arrays)
    print(json.dumps({"designs": len(seen), "groups": len(groups)}))


def load_models(path):
    with np.load(path, allow_pickle=False) as source:
        meta = json.loads(source["metadata"].item())
        methods = {
            name: {} for name in meta.get("methods", ("conditional", "marginal"))
        }
        for i, g in enumerate(meta["groups"]):
            for name, lookup in methods.items():
                lookup[g["key"]] = {
                    k: source[f"{i}/{name}/{k}"]
                    for k in ("precision", "mean", "conditional", "threshold")
                }
                lookup[g["key"]]["translation_free"] = name == "translation_free"
    return methods


def restore(panel, model):
    # Conditional mean displacement maximizes the local Gaussian density gain.
    x = np.array(panel["verts"], dtype=float)
    moved = np.zeros(len(x), dtype=bool)
    for _ in range(min(3, len(x))):
        gains, moves = signal(x.ravel(), model)
        gains[moved] = -np.inf
        peak = float(np.max(gains))
        tol = 1e-9 * max(1, peak) if model.get("translation_free") else 0.0
        if peak <= model["threshold"] + tol:
            break
        index = int(np.flatnonzero(gains >= peak - tol)[0])
        delta = moves[index]
        x[index] += delta * min(1, 5 / max(np.linalg.norm(delta), 1e-10))
        moved[index] = True
    return x


def proposal(pattern, geometry, lookup):
    q = pattern.copy()
    touched = 0
    covered = 0
    for p in geometry["panels"]:
        key = topology(p)
        if key not in lookup:
            continue
        panel = q.panels[p["name"]]
        if not np.array_equal(panel.vertices, p["verts"]):
            raise ValueError("Panel coordinate convention changed")
        covered += 1
        vertices = restore(p, lookup[key])
        touched += int(
            np.count_nonzero(np.linalg.norm(vertices - panel.vertices, axis=1) > 1e-7)
        )
        panel.vertices = vertices
        panel.sync_edges()
    return q, {
        "moved_vertices": touched,
        "covered_panels": covered,
        "all_panels": len(q.panels),
    }


def evaluate(args):
    methods = load_models(args.model)
    records = by_id(args.records, 500)
    clean = by_id(args.clean, 500)
    if list(clean) != list(records):
        raise ValueError("Validation views differ")
    with args.out.open("x", buffering=1) as f:
        for gid in list(records)[args.offset : args.offset + args.limit]:
            row, ref = records[gid], clean[gid]
            truth = ref["messages"][-1]["content"][0]["text"]
            if row["messages"][-1] != ref["messages"][-1]:
                raise ValueError("Reference declaration differs")
            raw, oracle, issues = text_to_pattern(
                truth, geometry_text=row["geometry_text"]
            )
            reference, _, problems = text_to_pattern(
                truth, geometry_text=ref["geometry_text"]
            )
            if schema_violations(issues + problems):
                raise ValueError("Broken program reference")
            geometry = json.loads(row["geometry_text"])
            raw_points = samples(raw)
            out = {"id": gid, "raw": score(raw, reference, raw_points, oracle)}
            for method, lookup in methods.items():
                candidate, stats = proposal(raw, geometry, lookup)
                out[method] = {
                    **stats,
                    **score(candidate, reference, raw_points, oracle),
                }
            print(json.dumps(out), file=f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("train")
    for k in ("train", "validation", "out"):
        fit.add_argument("--" + k, type=Path, required=True)
    fit.add_argument("--train-limit", type=int, default=16000)
    ev = sub.add_parser("evaluate")
    for k in ("model", "records", "clean", "out"):
        ev.add_argument("--" + k, type=Path, required=True)
    ev.add_argument("--offset", type=int, default=0)
    ev.add_argument("--limit", type=int, default=12)
    args = ap.parse_args()
    if args.action == "train":
        if args.train_limit < 1:
            ap.error("Expected positive training limit")
        train(args)
    else:
        if args.offset < 0 or args.limit < 1 or args.offset + args.limit > 500:
            ap.error("Invalid frozen validation range")
        evaluate(args)


if __name__ == "__main__":
    main()
