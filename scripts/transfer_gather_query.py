"""Select a second dimension by transferring native edit sensitivities from clean training designs."""

import argparse
import copy
import json
from collections import defaultdict
from itertools import combinations, islice
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from panel_shape_prior import topology as panel_key
from prepare_recovered_drapes import record_json
from replay_fixed_fullness_edits import DRAFT_ERRORS, controls, declared, node, topology
from trace_sparse_repairs import by_id

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import _canonical_panel
from sewable.harvest.reinstantiate import harvest_design


def key_panels(obj):
    return {p["name"]: panel_key(p) for p in obj["panels"]}


def matching_panels(pattern, keys, order):
    if order not in ("native", "canonical"):
        raise ValueError("Unknown panel vertex convention")
    names = set()
    for name in keys.keys() & pattern.panels.keys():
        p = pattern.panels[name]
        _, nv, ep, kinds = json.loads(keys[name])
        endpoints = p.endpoints
        if order == "canonical":
            _, endpoints, _ = _canonical_panel(p)
            if endpoints is None:
                endpoints = [(i, (i + 1) % len(p.edges)) for i in range(len(p.edges))]
        if (
            len(p.vertices) == nv
            and list(map(list, endpoints)) == ep
            and [e.kind for e in p.edges] == kinds
        ):
            names.add(name)
    return names


def local_edges(obj):
    return {
        tuple(e): float(v)
        for a, b, _, la, lb in obj["stitches"]
        for e, v in ((a, la), (b, lb))
    }


def train_neighbors(train, heldout, targets):
    best = defaultdict(list)
    seen = set()
    for row in map(json.loads, islice(train, 16000)):
        if (
            row["split"] != "train"
            or row["design_id"] in heldout
            or row["meta"].get("perturb_geometry")
        ):
            raise ValueError("Training source includes an invalid design or view")
        if row["design_id"] in seen or "__default_body__" not in row["id"]:
            continue
        seen.add(row["design_id"])
        obj = json.loads(row["geometry_text"])
        panels = key_panels(obj)
        lengths = local_edges(obj)
        declared_gathers = {
            (tuple(r[2]), tuple(r[1]))
            for r in json.loads(row["messages"][-1]["content"][0]["text"])[
                "constraints"
            ]
            if r[0] == "gather"
        }
        for gid, (short, long, tgt, obs) in targets.items():
            if (short, long) not in declared_gathers or any(
                panels.get(k[0]) != tgt[k[0]] or k not in lengths for k in (short, long)
            ):
                continue
            same = sum(panels.get(k) == v for k, v in tgt.items())
            score = (
                1
                - same / len(panels.keys() | tgt.keys())
                + sum(
                    abs(np.log(max(lengths[k], 1) / max(obs[k], 1)))
                    for k in (short, long)
                )
            )
            best[gid] = sorted([*best[gid], (float(score), row["id"].split(":")[0])])[
                :2
            ]
    return best, len(seen)


def response_bank(
    dataset, gid, short, long, *, query=None, all_feasible=False, primary_response=False
):
    batch, shape, sid = gid.split("__")
    root = dataset / batch / shape / sid
    bp = root / (sid + "_body_measurements.yaml")
    body = BodyParameters(str(bp))
    design = yaml.safe_load((root / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    knobs = dict(controls(design, yaml.safe_load(bp.read_text())["body"]))
    original, g = harvest_design(
        copy.deepcopy(design), copy.deepcopy(body), name=sid, fill_uncovered=False
    )
    sig = topology(original)
    if sig != topology(load_garmentcode(root / (sid + "_specification.json"))):
        return {}, {"unavailable": "Released and drafted topology differ"}
    r0 = declared(g, short, long)
    if r0 is None:
        return {}, {"unavailable": "Native gather unavailable"}
    order = [
        (name, i)
        for name in sorted(original.panels)
        for i in range(len(original.panels[name].edges))
    ]
    s0 = original.edge(short).length()

    def reading(p, r):
        return np.array(
            [
                p.edge(short).length(),
                s0 * (r - r0),
                *[p.edge(k).length() for k in order],
            ]
        )

    initial = reading(original, r0)
    columns = {}
    failed = 0
    for path, (v, scale, lo, hi) in knobs.items():
        h = 0.02 if hi >= 0.02 else -0.02
        d, b = copy.deepcopy(design), copy.deepcopy(body)
        if path[0] == "body":
            b.params[path[1]] = v + h * scale
            b.eval_dependencies()
        else:
            node(d, path[1:])["v"] = v + h * scale
        try:
            p, g = harvest_design(d, b, name=sid, fill_uncovered=False)
            factor = declared(g, short, long)
            if factor is None or topology(p) != sig:
                failed += 1
                continue
            col = (reading(p, factor) - initial) / h
            if np.linalg.norm(col[:2]) > 0.05:
                columns[path] = col
        except DRAFT_ERRORS:
            failed += 1
    goal = np.array([5.0, 0.0])
    families = defaultdict(list)
    for n in (1, 2):
        for keys in combinations(columns, n):
            j = np.column_stack([columns[k][:2] for k in keys])
            if np.linalg.cond(j) > 1000:
                continue
            u = np.linalg.lstsq(j, goal, rcond=None)[0]
            if np.max(abs(j @ u - goal)) > 0.001 or any(
                not knobs[k][2] <= x <= knobs[k][3]
                for k, x in zip(keys, u, strict=True)
            ):
                continue
            field = np.column_stack([columns[k][2:] for k in keys]) @ u
            families[tuple(sorted(k[0] for k in keys))].append(
                (float(np.linalg.norm(u)), keys, field)
            )
    fields = []
    for candidates in families.values():
        ranked = sorted(candidates, key=lambda c: (c[0], c[1]))
        for _, _, v in ranked if all_feasible else ranked[:2]:
            if not any(np.max(abs(v - w)) < 0.001 for w in fields):
                fields.append(v)
    counts = {"controls": len(columns), "invalid_probes": failed, "fields": len(fields)}
    if len(fields) < 2:
        return {}, counts
    spread = np.std(fields, axis=0)
    # Each compatible donor has equal weight regardless of its absolute response spread.
    if max(spread) < 0.5:
        return {}, counts
    if query is not None:
        if query not in order:
            return {}, counts
        idx = order.index(query)
        if spread[idx] < 0.5:
            return {}, counts
        centered = np.asarray(fields) - np.mean(fields, axis=0)
        x = centered[:, idx]
        slope = (x @ centered) / (x @ x + len(x) / 12)
        if primary_response:
            means = np.mean(fields, axis=0)
            # Each donor intervention requests +5 mm on the primary edge at fixed fullness.
            primary = (means - slope * means[idx]) / goal[0]
            return dict(
                zip(order, zip(primary, slope, strict=True), strict=True)
            ), counts
        return dict(zip(order, slope, strict=True)), counts
    return {
        k: float(v / max(spread))
        for k, v in zip(order, spread, strict=True)
        if k not in (short, long)
    }, counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("train", "sparse", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--study", type=Path, action="append", required=True)
    p.add_argument(
        "--all-feasible",
        action="store_true",
        help="Use all feasible one- and two-control donor solutions",
    )
    p.add_argument(
        "--vertex-order", choices=("canonical", "native"), default="canonical"
    )
    p.add_argument(
        "--only",
        action="append",
        help="Compute queries for these registered full garment IDs",
    )
    a = p.parse_args()
    held = by_id(a.sparse, 500)
    targets = {}
    for study in a.study:
        for gid in (study / "ids.txt").read_text().splitlines():
            if gid in targets:
                raise ValueError("Overlapping study cohorts")
            row = held[gid + ":geo2con"]
            obj = json.loads(row["geometry_text"])
            request = json.loads(
                (
                    study / gid.split("__")[-1] / "reference_5" / "export.json"
                ).read_text()
            )
            targets[gid] = (
                tuple(request["short"]),
                tuple(request["long"]),
                key_panels(obj),
                local_edges(obj),
            )
    a.out.mkdir(parents=True, exist_ok=True)
    with a.train.open() as f:
        neighbors, n = train_neighbors(
            f, {r["design_id"] for r in held.values()}, targets
        )
    manifest = {gid: [list(match) for match in rows] for gid, rows in neighbors.items()}
    record_json(a.out / "donors.json", {"designs": n, "neighbors": manifest})
    donor_cache = {}
    if a.only and not set(a.only) <= targets.keys():
        raise ValueError("Requested garment outside the registered cohorts")
    for gid, (short, long, panels, _) in targets.items():
        if a.only and gid not in a.only:
            continue
        path = a.out / (gid.split("__")[-1] + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            if (
                saved["id"] != gid
                or saved.get("vertex_order", "native") != a.vertex_order
                or saved.get("all_feasible", False) != a.all_feasible
            ):
                raise ValueError("Wrong saved query")
            continue
        scores = defaultdict(list)
        info = []
        for distance, donor in neighbors[gid]:
            key = (donor, short, long)
            if key not in donor_cache:
                try:
                    donor_cache[key] = response_bank(
                        a.dataset, donor, short, long, all_feasible=a.all_feasible
                    )
                except DRAFT_ERRORS as exc:
                    donor_cache[key] = (
                        {},
                        {"unavailable": f"{type(exc).__name__}: {exc}"},
                    )
            val, diag = donor_cache[key]
            # Compare only edges with the same indexed panel topology in both geometries.
            batch, shape, sid = donor.split("__")
            native = load_garmentcode(
                a.dataset / batch / shape / sid / (sid + "_specification.json")
            )
            matches = matching_panels(native, panels, a.vertex_order)
            for (name, i), v in val.items():
                if name in matches:
                    scores[name, i].append(v)
            info.append({"id": donor, "distance": distance, **diag})
        order = sorted(scores, key=lambda k: (-sum(scores[k]) / max(len(info), 1), k))
        answer = order[0] if order and sum(scores[order[0]]) > 0 else None
        record_json(
            path,
            {
                "id": gid,
                "vertex_order": a.vertex_order,
                "all_feasible": a.all_feasible,
                "selected_edge": answer,
                "donors": info,
                "supported_edges": len(order),
                "top": [[k, sum(scores[k]) / len(info)] for k in order[:5]],
            },
        )
        print(gid, answer, len(order), flush=True)
