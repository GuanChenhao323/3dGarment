"""Test whether the import record improves actual paper repair at a fixed movement budget."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from compare_visible_repairs import require_topology
from infer_shared_construction_factors import oriented_lengths
from measure_secondary_gather_edit import decode
from repair_single_endpoint import candidate
from score_repair_geometry import samples
from sewable.gen.schema import text_to_pattern
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges
from test_frozen_seam_memory import evaluate_view, parsed, read_view, sha, write_records


ARMS = ("untouched", "v2", "geometry_mod", "geometry_full")


def repair(pattern, decisions):
    moves = defaultdict(list)
    for op, flag in decisions.values():
        if op[0] != "gather" or not flag:
            continue
        a, b = tuple(op[1]), tuple(op[2])
        edge = pattern.edge(a)
        change = op[3] * pattern.edge(b).length() - edge.length()
        delta = candidate(edge, -1, change, 10.0)
        if delta is not None:
            vertex = pattern.panels[a[0]].endpoints[a[1]][1]
            moves[a[0], vertex].append(delta)
    if not moves:
        return pattern
    q = pattern.copy()
    for (name, vertex), displacements in moves.items():
        q.panels[name].vertices[vertex] += np.mean(displacements, axis=0)
    for name in {name for name, _ in moves}:
        q.panels[name].sync_edges()
    if _degenerate_edges(q, SolverConfig().min_edge_mm, pattern):
        return pattern
    return q


def test_one(cr, dr, clean_pred, current_pred):
    g = dr["geometry_text"]
    native, _, _ = text_to_pattern(current_pred["text"], geometry_text=g)
    history = write_records(oriented_lengths(json.loads(cr["geometry_text"])), parsed(clean_pred))
    decisions = evaluate_view(oriented_lengths(json.loads(g)), parsed(current_pred), history)
    truth = cr["messages"][-1]["content"][0]["text"]
    if truth != dr["messages"][-1]["content"][0]["text"]:
        raise ValueError("Different program")
    clean, graph = decode(truth, cr["geometry_text"])
    raw, _ = decode(truth, g)
    reference, received = samples(clean), samples(raw)
    intact = np.linalg.norm(reference - received, axis=1) < 1e-6
    cv = valid_seams(clean, graph)[0]
    dv = valid_seams(raw, graph)[0]
    comparable = not native.meta["rejected"]
    if comparable:
        try:
            require_topology(raw, native)
        except ValueError:
            comparable = False
        else:
            comparable = np.allclose(samples(native), received, rtol=0, atol=1e-6)
    rows = {}
    for arm in ARMS:
        pattern = raw
        if arm != "untouched" and comparable:
            pattern = repair(native, decisions[arm])
        checked = dv if pattern is raw else valid_seams(pattern, graph)[0]
        xy = samples(pattern)
        err = np.linalg.norm(xy - reference, axis=1)
        rows[arm] = dict(garments=1, incomparable=int(not comparable), eligible=len(cv),
                         broken=len(cv - dv), recovered=len((cv - dv) & checked),
                         lost=len((cv & dv) - checked), points=len(err),
                         error_mm_sum=float(err.sum()), intact_points=int(intact.sum()),
                         intact_over_1mm=int(np.sum(intact & (err > 1))),
                         moved_garments=int(np.any(np.linalg.norm(xy - received, axis=1) > 1e-6)))
    return rows


def run(root, out, limit):
    clean_dir, sparse_dir = root / "pred_clean", root / "pred_sparse"
    cm, cp = read_view(clean_dir, 128)
    dm, dp = read_view(sparse_dir, 128)
    if any(cm[k] != dm[k] for k in ("ids", "revision", "adapter_sha256", "config_sha256")):
        raise ValueError("Mismatched decoder views")
    out.mkdir(parents=True, exist_ok=False)
    totals = {a: Counter() for a in ARMS}
    with Path(cm["records"]).open() as clean, Path(dm["records"]).open() as sparse, (
            out / "garments.jsonl").open("w") as details:
        for i, rid in enumerate(cm["ids"][:limit]):
            cr, dr = json.loads(next(clean)), json.loads(next(sparse))
            if cr["id"] != rid or dr["id"] != rid or cr["design_id"] != dr["design_id"]:
                raise ValueError("Mismatched garment")
            rows = test_one(cr, dr, cp[i], dp[i])
            details.write(json.dumps(dict(id=rid, design=cr["design_id"], arms=rows)) + "\n")
            for arm, data in rows.items():
                totals[arm].update(data)
    with (out / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["arm", *totals["untouched"], "outline_mae_mm"])
        writer.writeheader()
        for arm, row in totals.items():
            writer.writerow(dict(arm=arm, **row, outline_mae_mm=row["error_mm_sum"] / row["points"]))
    files = [Path(__file__), Path(__file__).with_name("test_frozen_seam_memory.py")]
    for folder in (clean_dir, sparse_dir):
        files.extend(folder / name for name in ("batch_protocol.json", "raw.jsonl"))
    (out / "protocol.json").write_text(json.dumps({str(p): sha(p) for p in files}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    run(args.root, args.out, args.limit)
