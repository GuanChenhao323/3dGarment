"""Learn bounded panel displacements from paired training drafts, with optional seam intent."""

import argparse
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from panel_shape_prior import topology

from sewable.check.seamline import seam_line_residual
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def coordinates(panel):
    vertices = np.asarray(panel["verts"], dtype=float)
    ends = panel.get("ep", [(i, (i + 1) % len(vertices)) for i in range(len(vertices))])
    points = list(vertices)
    for (i, j), token in zip(ends, panel["edges"], strict=True):
        kind = token[0]
        if kind == "quad":
            points.append((vertices[i] + vertices[j]) / 2 + token[1])
        elif kind == "cubic":
            points.extend((vertices[i] + token[1], vertices[j] + token[2]))
        elif kind not in ("arc", "line"):
            raise ValueError(f"Unknown geometry token {kind}")
    return np.asarray(points)


def residuals(declaration, a, la, lb):
    if tuple(declaration[1]) != tuple(a):
        return residuals(declaration, declaration[1], lb, la)[::-1]
    kind = declaration[0]
    if kind == "seam_equal":
        return lb - la, la - lb
    if kind == "gather":
        factor = float(declaration[3])
        return lb * factor - la, la / factor - lb
    if kind == "ease":
        factor = 1 + float(declaration[3])
        return np.clip(la, lb, lb * factor) - la, np.clip(lb, la / factor, la) - lb
    raise ValueError(kind)


def features(geometry, labels):
    # Multiple stitch incidences share a slot by averaging available observations.
    contact = defaultdict(list)
    for a, b, _, la, lb in geometry["stitches"]:
        cs = (
            labels.get(pair(a, b), [])
            if labels is not None
            else [length_relation(a, b, la, lb)]
        )
        da, db = residuals(cs[0], a, la, lb) if len(cs) == 1 else (0, 0)
        contact[tuple(a)].append((la, lb, np.clip(da, -25, 25)))
        contact[tuple(b)].append((lb, la, np.clip(db, -25, 25)))
    for panel in geometry["panels"]:
        data = np.array(
            [
                np.mean(contact[k], axis=0) if k in contact else (0, 0, 0)
                for k in ((panel["name"], i) for i in range(len(panel["edges"])))
            ]
        )
        xy = coordinates(panel)
        x = np.r_[xy.ravel(), data[:, :2].ravel(), data[:, 2]]
        yield panel["name"], topology(panel), xy, x, x.size - len(data)


def parameters(x, y):
    mx, my = x.mean(axis=0), y.mean(axis=0)
    dx = x - mx
    # One square millimetre ridge penalty on the population covariance.
    weights = np.linalg.solve(dx.T @ dx + len(x) * np.eye(dx.shape[1]), dx.T @ (y - my))
    return weights, my - mx @ weights


def fit(args):
    groups = defaultdict(list)
    seen = set()
    digest = hashlib.sha256()
    with ExitStack() as stack:
        files = [
            stack.enter_context(p.open()) for p in (args.clean, args.sparse, args.broad)
        ]
        for lines in islice(zip(*files, strict=True), args.limit):
            clean, sparse, broad = map(json.loads, lines)
            design = clean["design_id"]
            if any(
                r["id"] != clean["id"]
                or r["design_id"] != design
                or r["split"] != "train"
                for r in (clean, sparse, broad)
            ):
                raise ValueError("Unaligned training streams")
            if design in seen or "__default_body__" not in clean["id"]:
                continue
            seen.add(design)
            noisy = (sparse, broad)[hashlib.sha256(design.encode()).digest()[0] % 2]
            if clean["messages"][-1] != noisy["messages"][-1] or clean["meta"].get(
                "vocab"
            ) != noisy["meta"].get("vocab"):
                raise ValueError(
                    "Training pair differs in declared program or encoding"
                )
            label = clean["messages"][-1]["content"][0]["text"]
            for value in (
                clean["id"],
                clean["geometry_text"],
                noisy["geometry_text"],
                label,
            ):
                digest.update(value.encode() + b"\0")
            target = relations(label)
            clean_features = {
                row[0]: row
                for row in features(json.loads(clean["geometry_text"]), target)
            }
            for name, key, xy, x, n in features(
                json.loads(noisy["geometry_text"]), target
            ):
                _, refkey, ref, clean_x, _ = clean_features[name]
                if key != refkey or len(groups[key]) >= args.cap:
                    continue
                groups[key].append((x, clean_x, (ref - xy).ravel(), n))
    arrays, keys = {}, []
    for key, group in sorted(groups.items()):
        if len(group) < args.minimum:
            continue
        i = len(keys)
        keys.append([key, len(group)])
        x = np.stack([v for row in group for v in row[:2]])
        y = np.stack(
            [v for _, _, delta, _ in group for v in (delta, np.zeros_like(delta))]
        )
        for arm, stop in (("geometry", group[0][-1]), ("intent", x.shape[1])):
            arrays[f"{i}/{arm}/w"], arrays[f"{i}/{arm}/b"] = parameters(x[:, :stop], y)
    if not keys:
        raise ValueError("No sufficiently frequent training topology")
    meta = {
        "groups": keys,
        "designs": sorted(seen),
        "training_digest": digest.hexdigest(),
        "limit": args.limit,
        "minimum": args.minimum,
        "cap": args.cap,
    }
    with args.out.open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(meta), **arrays)
    print(
        json.dumps(
            {
                "designs": len(seen),
                "groups": len(keys),
                "training_digest": digest.hexdigest(),
            }
        )
    )


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        models = {
            key: {
                arm: (archive[f"{i}/{arm}/w"], archive[f"{i}/{arm}/b"])
                for arm in ("geometry", "intent")
            }
            for i, (key, _) in enumerate(meta["groups"])
        }
    return models, meta


def implicated_edges(geometry, predicted):
    flagged = set()
    for a, b, _, la, lb in geometry["stitches"]:
        rows = predicted.get(pair(a, b), [])
        if len(rows) != 1:
            continue
        declaration = rows[0]
        if tuple(a) != tuple(declaration[1]):
            la, lb = lb, la
        factor = declaration[3] if len(declaration) > 3 else None
        if seam_line_residual(declaration[0], la, lb, factor) > 3:
            flagged.update((tuple(a), tuple(b)))
    return flagged


def shuffle_slots(active, nvertices, garment, panel):
    """Match the active counts within each panel and slot kind."""
    seed = hashlib.sha256(
        json.dumps([garment, panel, "slot-mask-v1"]).encode()
    ).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "big"))
    return np.r_[
        rng.permutation(active[:nvertices]), rng.permutation(active[nvertices:])
    ]


def incident_slots(name, nvertices, endpoints, controls, flagged):
    active = np.zeros(nvertices + sum(controls), dtype=bool)
    pos = nvertices
    for i, (ends, count) in enumerate(zip(endpoints, controls, strict=True)):
        if (name, i) in flagged:
            active[list(ends)] = True
            active[pos : pos + count] = True
        pos += count
    return active


def bounded_step(x, model):
    w, b = model
    delta = (x @ w + b).reshape(-1, 2)
    return delta * np.minimum(
        1, 5 / np.maximum(1e-12, np.linalg.norm(delta, axis=1, keepdims=True))
    )


def proposed(
    raw, geometry, labels, models, arm, flagged=None, shuffle_id=None, scaler=None
):
    q = raw.copy()
    covered, maximum = 0, 0.0
    for name, key, xy, x, n in features(geometry, labels):
        if key not in models:
            continue
        covered += 1
        delta = bounded_step(x[:n] if arm == "geometry" else x, models[key][arm])
        panel = q.panels[name]
        active = None
        if flagged is not None:
            controls = [
                len(edge.pts) - 2 if edge.kind in ("quadratic", "cubic") else 0
                for edge in panel.edges
            ]
            active = incident_slots(
                name, len(panel.vertices), panel.endpoints, controls, flagged
            )
            if shuffle_id is not None:
                active = shuffle_slots(active, len(panel.vertices), shuffle_id, name)
        if scaler is not None:
            delta *= scaler(delta, active)[:, None]
        elif active is not None:
            delta[~active] = 0
        inner = [
            (e, k)
            for e in panel.edges
            if e.kind in ("quadratic", "cubic")
            for k in range(1, len(e.pts) - 1)
        ]
        actual = np.array([*panel.vertices, *(e.pts[k] for e, k in inner)])
        if not np.allclose(actual, xy, atol=1e-7, rtol=0):
            raise ValueError("Encoded and native panel slot orders differ")
        points = xy + delta
        panel.vertices = points[: len(panel.vertices)].copy()
        for value, (edge, k) in zip(points[len(panel.vertices) :], inner, strict=True):
            edge.pts[k] = value.copy()
        panel.sync_edges()
        maximum = max(maximum, float(np.linalg.norm(delta, axis=1).max()))
    degenerate = bool(_degenerate_edges(q, SolverConfig().min_edge_mm, raw))
    return (raw if degenerate else q), {
        "covered": covered,
        "panels": len(q.panels),
        "proposed_max_mm": maximum,
        "degenerate": degenerate,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clean", "sparse", "broad", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--limit", type=int, default=16000)
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--minimum", type=int, default=32)
    fit(p.parse_args())
