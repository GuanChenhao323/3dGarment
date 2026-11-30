"""Cross the choice of moving endpoint with a local seam-preservation check."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from compare_visible_repairs import require_topology
from infer_shared_construction_factors import oriented_lengths
from learn_paired_panel_repairs import residuals
from measure_secondary_gather_edit import decode
from repair_frozen_seam_memory import repair
from repair_single_endpoint import candidate, guarded_proposal, propose
from score_repair_geometry import samples
from sewable.gen.schema import text_to_pattern
from test_frozen_seam_memory import evaluate_view, parsed, read_view, sha, write_records


def options(pattern, decisions):
    choices = []
    for key, (op, flag) in sorted(decisions.items()):
        if not flag or op[0] != "gather":
            continue
        refs = [tuple(r) for r in op[1:3]]
        lengths = [pattern.edge(r).length() for r in refs]
        alternatives = []
        for ref, change in zip(refs, residuals(op, refs[0], *lengths)):
            name, index = ref
            for tip, vertex in zip((0, -1), pattern.panels[name].endpoints[index]):
                delta = candidate(pattern.edge(ref), tip, change, 10.)
                if delta is not None:
                    length = float(np.linalg.norm(delta))
                    if length > 1e-8:
                        alternatives.append((name, vertex, tip, delta, length, -length))
        if alternatives:
            fixed = (refs[0][0], pattern.panels[refs[0][0]].endpoints[refs[0][1]][1], -1)
            choices.append((key, fixed, alternatives))
    return choices


def routed(pattern, decisions, control=False):
    label = {key: [op] for key, (op, _) in decisions.items()}
    choices = options(pattern, decisions)
    all_ends = [(key, ends) for key, _, ends in choices]
    guarded = guarded_proposal(pattern, all_ends, label, False)[0]
    if control:
        return {"v2_guarded": guarded}
    fixed = [(key, [e for e in ends if e[:3] == endpoint]) for key, endpoint, ends in choices]
    return dict(fixed=repair(pattern, decisions),
                fixed_guarded=guarded_proposal(pattern, [(k, ends) for k, ends in fixed if ends], label, False)[0],
                four_minimum=propose(pattern, [ends for _, ends in all_ends], "either")[0],
                four_guarded=guarded)


def vertex_motion(received, clean, result):
    original, incoming, output = [np.concatenate([p.panels[n].vertices for n in sorted(p.panels)])
                                  for p in (clean, received, result)]
    dirty = np.linalg.norm(original - incoming, axis=1) > 1e-6
    moved = np.linalg.norm(output - incoming, axis=1) > 1e-6
    return int(np.sum(dirty & moved)), int(np.sum(~dirty & moved))


def evaluate(cr, dr, cp, dp, witness=False, ranker=None):
    g = dr["geometry_text"]
    source = write_records(oriented_lengths(json.loads(cr["geometry_text"])), parsed(cp))
    arms = evaluate_view(oriented_lengths(json.loads(g)), parsed(dp), source)
    native, _, _ = text_to_pattern(dp["text"], geometry_text=g)
    truth = cr["messages"][-1]["content"][0]["text"]
    if cr["messages"][-1] != dr["messages"][-1] or cr["design_id"] != dr["design_id"]:
        raise ValueError("Mismatched pair")
    clean, graph = decode(truth, cr["geometry_text"])
    raw, _ = decode(truth, g)
    ref, received = samples(clean), samples(raw)
    comparable = not native.meta["rejected"]
    if comparable:
        try:
            require_topology(raw, native)
        except ValueError:
            comparable = False
        else:
            comparable = np.allclose(samples(native), received, atol=1e-6, rtol=0)
    keys = (("untouched", "v2_guarded", "fixed", "fixed_guarded", "four_minimum", "four_guarded")
            if ranker is None else ranker.ARMS)
    patterns = dict.fromkeys(keys, raw)
    if comparable and ranker is None:
        patterns.update(routed(native, arms["v2"], True))
        patterns.update(routed(native, arms["geometry_mod"]))
    elif comparable:
        patterns.update(ranker.rank_repairs(native, arms, source))
    cv, dv = [valid_seams(p, graph)[0] for p in (clean, raw)]
    intact = np.linalg.norm(received - ref, axis=1) <= 1e-6
    metrics, trace = {}, {}
    for arm, pat in patterns.items():
        checked = dv if pat is raw else valid_seams(pat, graph)[0]
        err = np.linalg.norm(samples(pat) - ref, axis=1)
        dirty_moves, clean_moves = vertex_motion(raw, clean, pat)
        metrics[arm] = dict(garments=1, incomparable=int(not comparable), broken=len(cv - dv),
                            recovered=len((cv - dv) & checked), lost=len((cv & dv) - checked),
                            points=len(err), error_sum_mm=float(err.sum()),
                            intact_over_1mm=int(np.sum(intact & (err > 1))),
                            dirty_vertices_moved=dirty_moves, clean_vertices_moved=clean_moves)
        if witness:
            trace[arm] = dict(recovered=sorted((cv - dv) & checked), lost=sorted((cv & dv) - checked))
    return metrics, trace


def summarize(view, rows, reference):
    rng = np.random.default_rng(20261201)
    if len({r["design"] for r in rows}) != len(rows):
        raise ValueError("Design bootstrap requires one record per design")
    draws = rng.integers(len(rows), size=(2000, len(rows)))
    for arm in rows[0]["arms"]:
        total = Counter()
        for r in rows:
            total.update(r["arms"][arm])
        rec = dict(view=view, arm=arm, reference=reference, **total, mae_mm=total["error_sum_mm"] / total["points"])
        for k in ("recovered", "lost", "intact_over_1mm", "error_sum_mm"):
            delta = np.array([r["arms"][arm][k] - r["arms"][reference][k] for r in rows])
            lo, hi = np.percentile(delta[draws].sum(axis=1), [2.5, 97.5])
            rec[k + "_delta_lo"], rec[k + "_delta_hi"] = round(lo, 3), round(hi, 3)
        yield rec


def run(root, out, cohort, limit, ranker=None):
    replica = cohort == "replication"
    clean_dir, sparse_dir, n = ((root / "paired_replication128/pred_clean",
                                  root / "paired_replication128/pred_sparse", 128)
                                 if replica else (root / "clean", root / "sparse", 500))
    cm, cp = read_view(clean_dir, n)
    dm, dp = read_view(sparse_dir, n)
    if any(cm[k] != dm[k] for k in ("ids", "adapter_sha256", "revision", "config_sha256")):
        raise ValueError("Mismatched prediction manifests")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with Path(cm["records"]).open() as c, Path(dm["records"]).open() as d, (
            out / "garments.jsonl").open("w", buffering=1) as stream:
        for i, rid in enumerate(cm["ids"][:limit]):
            cr, dr = json.loads(next(c)), json.loads(next(d))
            if rid != cr["id"] or rid != dr["id"]:
                raise ValueError("Mismatched roster")
            metrics, trace = evaluate(cr, dr, cp[i], dp[i], replica and i == 0, ranker)
            if trace:
                (out / "witness.json").write_text(json.dumps(trace, indent=2))
            row = dict(id=rid, design=cr["design_id"], arms=metrics)
            stream.write(json.dumps(row) + "\n")
            rows.append(row)
    parts = ([("witness", rows[:1]), (f"other{len(rows)-1}", rows[1:])] if replica
             else [(f"original{len(rows)}", rows)])
    reference = "four_guarded" if ranker else "fixed"
    summary = [r for view, group in parts if group for r in summarize(view, group, reference)]
    with (out / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out / "protocol.json").write_text(json.dumps(dict(cohort=cohort, limit=limit,
        source=sha(Path(__file__)), ranker=sha(Path(ranker.__file__)) if ranker else None,
        manifests=[sha(f / "batch_protocol.json") for f in (clean_dir, sparse_dir)],
        predictions=[sha(f / "raw.jsonl") for f in (clean_dir, sparse_dir)]), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("cohort", choices=("original", "replication"))
    cli.add_argument("--limit", type=int)
    cli.add_argument("--rank-by-history", action="store_true")
    args = cli.parse_args()
    if args.rank_by_history:
        import rank_endpoint_history as ranker
    else:
        ranker = None
    run(args.root, args.out, args.cohort, args.limit, ranker)
