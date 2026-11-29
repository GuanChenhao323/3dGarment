"""Infer a gather factor from separate sewing lines that share a variable in training programs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations, islice
from pathlib import Path
from statistics import median

import numpy as np
from calibrate_seam_residuals import relations
from evaluate_contextual_seam_lengths import selected_rows
from panel_shape_prior import topology
from prepare_recovered_drapes import record_json
from transfer_seam_topology import layout

from sewable.core.constraints import GATHER_MIN


def view_identity(rows):
    vocabs = {row["meta"].get("vocab", "sgsl-1") for row in rows.values()}
    if len(vocabs) != 1:
        raise ValueError("Mixed geometry vocabularies")
    signature = hashlib.sha256()
    for gid, row in sorted(rows.items()):
        signature.update(
            json.dumps([gid, row["geometry_text"]], separators=(",", ":")).encode()
        )
        signature.update(b"\n")
    return {
        "geometry_sha256": signature.hexdigest(),
        "vocab": vocabs.pop(),
        "garments": len(rows),
    }


def oriented_lengths(obj):
    out = {}
    for left, right, _, x, y in obj["stitches"]:
        a, b = tuple(left), tuple(right)
        if (a, b) in out or (b, a) in out:
            raise ValueError("Ambiguous observed stitch")
        out[a, b], out[b, a] = (x, y), (y, x)
    return out


def material_vertices(obj, close_darts=False):
    endpoints = {}
    for p in obj["panels"]:
        n = len(p["verts"])
        for i, (u, v) in enumerate(p.get("ep", [(i, (i + 1) % n) for i in range(n)])):
            endpoints[p["name"], i] = ((p["name"], u), (p["name"], v))
    parent = {}

    def root(v):
        while v in parent:
            v = parent[v]
        return v

    if close_darts:
        incidence = Counter(tuple(edge) for s in obj["stitches"] for edge in s[:2])
        for left, right, flip, *_ in obj["stitches"]:
            a, b = tuple(left), tuple(right)
            if a[0] != b[0] or a == b or max(incidence[a], incidence[b]) != 1:
                continue
            first, second = endpoints[a], endpoints[b]
            if flip:
                second = second[::-1]
            matches = list(zip(first, second, strict=True))
            # A dart has one common apex which its declared stitching fixes.
            if (
                len(set(first) & set(second)) != 1
                or sum(u == v for u, v in matches) != 1
            ):
                continue
            u, v = next((root(u), root(v)) for u, v in matches if u != v)
            if u != v:
                parent[max(u, v)] = min(u, v)
    return {edge: {root(u), root(v)} for edge, (u, v) in endpoints.items()}


def linked_edges(designs):
    """Match exact activation and factor histories, including designs with no gather."""
    edges = sorted({k for d in designs for k in d})
    signatures = defaultdict(list)
    anchors = set()
    for edge in edges:
        signature = tuple(d[edge][0] if edge in d else None for d in designs)
        values = [v for v in signature if v is not None]
        if len(values) < 15 or len(set(values)) < 3:
            continue
        signatures[signature].append(edge)
        clean_error = [d[edge][1] for d in designs if edge in d]
        if np.quantile(clean_error, 0.95, method="higher") <= 3:
            anchors.add(edge)
    return {
        edge: [peer for peer in group if peer in anchors and peer != edge]
        for group in signatures.values()
        if len(group) >= 2
        for edge in group
    }


def contexts(obj, scope):
    if scope == "garment":
        key = layout(obj)
        return [(key, key[1])]
    named = {p["name"]: topology(p) for p in obj["panels"]}
    blocks = defaultdict(list)
    for a, b, *_ in obj["stitches"]:
        edge = tuple(sorted((tuple(a), tuple(b))))
        panels = tuple(sorted({a[0], b[0]}))
        centers = [panels] if scope == "interface" else [(n,) for n in panels]
        for center in centers:
            blocks[center].append(edge)
    out = []
    for center, edges in blocks.items():
        neighbors = sorted({r[0] for edge in edges for r in edge})
        pairs = tuple(sorted(edges))
        out.append(((center, tuple(named[n] for n in neighbors), pairs), pairs))
    return out


def fit(train, excluded, scope):
    rows, seen = defaultdict(list), set()
    fingerprint = hashlib.sha256()
    with train.open("rb") as f:
        for line in islice(f, 16000):
            fingerprint.update(line)
            r = json.loads(line)
            design = r["design_id"]
            if (
                r["split"] != "train"
                or r["meta"].get("perturb_geometry")
                or design in excluded
            ):
                raise ValueError("Expected disjoint clean training designs")
            if "__default_body__" not in r["id"] or design in seen:
                continue
            seen.add(design)
            obj = json.loads(r["geometry_text"])
            lengths = oriented_lengths(obj)
            observed = {}
            for entries in relations(r["messages"][-1]["content"][0]["text"]).values():
                if len(entries) != 1 or entries[0][0] != "gather":
                    continue
                c = entries[0]
                e = tuple(map(tuple, c[1:3]))
                if e in lengths:
                    x, y = lengths[e]
                    observed[e] = (c[3], abs(x / c[3] - y))
            for key, edges in contexts(obj, scope):
                local = {
                    e: observed[e]
                    for pair in edges
                    for e in (pair, pair[::-1])
                    if e in observed
                }
                rows[key].append(local)
    banks = {k: linked_edges(ds) for k, ds in rows.items() if len(ds) >= 15}
    return banks, {
        "training_designs": len(seen),
        "training_sha256": fingerprint.hexdigest(),
        "eligible_layouts": len(banks),
        "linked_directed_edges": sum(len(v) for v in banks.values()),
        "edges_with_two_anchors": sum(
            len(peers) >= 2 for v in banks.values() for peers in v.values()
        ),
    }


def estimate(target, peers, lengths, vertices, independent):
    def sites(edge):
        return vertices[edge[0]] | vertices[edge[1]]

    keep = [
        p
        for p in peers
        if min(lengths[p]) > 0
        and (not independent or sites(target).isdisjoint(sites(p)))
    ]
    if not keep:
        return None
    factor = round(median(lengths[p][0] / lengths[p][1] for p in keep), 3)
    if factor < 1 + GATHER_MIN:
        return None
    agreeing = [p for p in keep if abs(lengths[p][0] / factor - lengths[p][1]) <= 1]
    if independent and (
        2 * len(agreeing) <= len(keep)
        or not any(sites(p).isdisjoint(sites(q)) for p, q in combinations(agreeing, 2))
    ):
        return None
    return factor, len(keep), len(agreeing)


def contiguous_run(target, peers, vertices):
    """Find a single nonbranching run of coupled segments on the same two panels."""
    panels = tuple(e[0] for e in target)
    candidates = {target, *(p for p in peers if tuple(e[0] for e in p) == panels)}
    keep, frontier = set(), [target]
    while frontier:
        p = frontier.pop()
        if p in keep:
            continue
        keep.add(p)
        frontier.extend(
            q
            for q in candidates - keep
            if all(
                not vertices[a].isdisjoint(vertices[b])
                for a, b in zip(p, q, strict=True)
            )
        )
    if len(keep) < 2:
        return []
    for side in (0, 1):
        edges = {p[side] for p in keep}
        degree = Counter(v for edge in edges for v in vertices[edge])
        if (
            len(edges) != len(keep)
            or any(len(vertices[e]) != 2 for e in edges)
            or max(degree.values()) > 2
            or sum(n == 1 for n in degree.values()) != 2
        ):
            return []
    return sorted(keep)


def run_estimate(run, lengths, use_total):
    if not run or any(min(lengths[p]) <= 0 for p in run):
        return None
    long, short = zip(*(lengths[p] for p in run), strict=True)
    ratios = [x / y for x, y in zip(long, short, strict=True)]
    factor = round(sum(long) / sum(short) if use_total else median(ratios), 3)
    if factor < 1 + GATHER_MIN:
        return None
    return (
        factor,
        len(run),
        sum(abs(x / factor - y) <= 1 for x, y in zip(long, short, strict=True)),
    )


def run(a):
    roster = (
        None
        if str(a.roster) == "first500"
        else set(json.loads(a.roster.read_text())["ids"])
    )
    views = [
        (name, selected_rows(path, 500, roster), raw) for name, path, raw in a.view
    ]
    excluded = {r["design_id"] for _, rows, _ in views for r in rows.values()}
    bank, info = fit(a.train, excluded, a.scope)
    if a.scope != "garment":
        info["scope"] = a.scope
    record_json(a.out / "fit.json", info)
    for name, rows, raw in views:
        predictions = selected_rows(raw, None, set(rows))
        output, traces = defaultdict(list), defaultdict(list)
        for gid, row in rows.items():
            if row["split"] != "val":
                raise ValueError("Expected validation input")
            obj = json.loads(row["geometry_text"])
            lengths, vertices = oriented_lengths(obj), material_vertices(obj)
            closed_vertices = (
                material_vertices(obj, close_darts=True)
                if any(mode.startswith("dart_") for mode in a.policies)
                else vertices
            )
            links = defaultdict(set)
            for key, _ in contexts(obj, a.scope):
                for target, peers in bank.get(key, {}).items():
                    links[target].update(peers)
            for mode in a.policies:
                text = predictions[gid]["text"]
                try:
                    parsed = json.loads(text)
                    observed = relations(text)
                except (ValueError, TypeError, KeyError, IndexError):
                    parsed, observed = {}, {}
                edits = []
                for cs in observed.values():
                    if len(cs) != 1 or cs[0][0] != "gather":
                        continue
                    c = cs[0]
                    target = tuple(map(tuple, c[1:3]))
                    peers = sorted(links.get(target, ()))
                    if mode.startswith(("run_", "dart_")):
                        sites = (
                            closed_vertices if mode.startswith("dart_") else vertices
                        )
                        segment_run = (
                            contiguous_run(target, peers, sites) if peers else []
                        )
                        answer = run_estimate(
                            segment_run, lengths, mode.endswith("_total")
                        )
                    else:
                        answer = estimate(
                            target, peers, lengths, vertices, mode == "independent"
                        )
                    if answer and answer[0] != c[3]:
                        edits.append((target, c[3], answer))
                if edits:
                    changes = {e: answer[0] for e, _, answer in edits}
                    for c in parsed["constraints"]:
                        if c[0] == "gather":
                            e = tuple(map(tuple, c[1:3]))
                            if e in changes:
                                c[3] = changes[e]
                    text = json.dumps(parsed, separators=(",", ":"))
                    traces[mode].append({"id": gid, "changes": edits})
                output[mode].append({"id": gid, "text": text})
        source = view_identity(rows)
        for mode, records in output.items():
            path = a.out / f"{name}_{mode}.jsonl"
            content = "".join(json.dumps(r) + "\n" for r in records).encode()
            if path.exists() and path.read_bytes() != content:
                raise ValueError("Existing prediction differs")
            if not path.exists():
                path.write_bytes(content)
            record_json(a.out / f"{name}_{mode}_input.json", source)
            record_json(
                a.out / f"{name}_{mode}_changes.json",
                json.loads(json.dumps(traces[mode])),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--policies",
        nargs="+",
        choices=(
            "median",
            "independent",
            "run_total",
            "run_median",
            "dart_total",
            "dart_median",
        ),
        default=["median", "independent"],
    )
    p.add_argument(
        "--scope", choices=("garment", "interface", "panel"), default="garment"
    )
    for key in ("train", "roster", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument(
        "--view",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "RECORDS", "RAW"),
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args)
