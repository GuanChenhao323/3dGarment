"""Pair archived generator outputs across views and score label-free import records."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from grade_official_damage_decisions import grade
from infer_shared_construction_factors import oriented_lengths
from measure_secondary_gather_edit import decode
from sewable.check.seamline import seam_line_residual
from sewable.core.constraints import GATHER_MIN

H = 1 / 64
ARMS = ("v2", "current_geometry", "geometry_mod", "prediction_mod",
        "geometry_mod_current_seed", "geometry_ordered", "geometry_full", "prediction_full")
VIEWS = (("broad", "clean", "pert", 500), ("sparse", "clean", "sparse", 500),
         ("replication", "paired_replication128/pred_clean",
          "paired_replication128/pred_sparse", 128))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_view(folder, n):
    meta = json.loads((folder / "batch_protocol.json").read_text())
    report = json.loads((folder / "summary.json").read_text())
    predictions = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    if (report["n"] != n or len(set(meta["ids"])) != n or len(meta["ids"]) != n
            or [p["id"] for p in predictions] != meta["ids"]
            or any(report[k] != meta[k] for k in ("adapter", "records"))):
        raise ValueError(f"Incomplete decoder output in {folder}")
    return meta, predictions


def parsed(prediction):
    try:
        return relations(prediction["text"])
    except (ValueError, KeyError, IndexError, TypeError):
        return {}


def signed_factor(key, op):
    if len(op) != 4 or op[0] != "gather" or not math.isfinite(op[3]) or op[3] <= 1:
        return None
    return math.log2(op[3]) * (1 if tuple(op[1]) == key[0] else -1)


def mark(z):
    if z is None:
        return 7
    return math.floor(z / H + 0.5) % 7


def nearest_cell(seed, residue):
    if residue == 7:
        return seed
    j = residue + 7 * math.floor((seed / H - residue) / 7 + 0.5)
    return min(max(seed, (j - 0.5) * H), (j + 0.5) * H)


def write_records(sizes, labels):
    history = {}
    for k in sizes:
        if k != pair(*k):
            continue
        a, b = sizes[k]
        z = math.log2(a / b) if min(a, b) > 0 else None
        obs = labels.get(k, [])
        p = signed_factor(k, obs[0]) if len(obs) == 1 else None
        ordered = 7 if z is None else max(0, min(6, math.floor((z + 2) * 7 / 4)))
        history[k] = (mark(z), mark(p), ordered, z, p)
    return history


def evaluate_view(sizes, labels, history):
    answers = {arm: {} for arm in ARMS}
    for k, ops in labels.items():
        if len(ops) != 1 or k not in sizes:
            continue
        op = ops[0]
        a, b = sizes[tuple(op[1]), tuple(op[2])]
        seed = signed_factor(k, op)
        factors = {}
        if seed is not None and min(a, b) > 0:
            mg, mp, ordered, z, p = history[k]
            sign = 1 if tuple(op[1]) == k[0] else -1
            current = sign * math.log2(a / b)
            lower = -math.inf if ordered == 0 else -2 + ordered * 4 / 7
            upper = math.inf if ordered == 6 else -2 + (ordered + 1) * 4 / 7
            proposed = (current, nearest_cell(seed, mg), nearest_cell(seed, mp),
                        nearest_cell(current, mg), min(max(seed, lower), upper) if ordered != 7 else seed,
                        z, p)
            for arm, value in zip(ARMS[1:], proposed):
                if value is not None and value * sign >= math.log2(1 + GATHER_MIN):
                    factors[arm] = 2 ** (value * sign)
        for arm in ARMS:
            guess = [*op[:3], factors[arm]] if arm in factors else op
            flag = seam_line_residual(guess[0], a, b, guess[3] if len(guess) > 3 else None) > 3
            answers[arm][k] = (guess, flag)
    return answers


def score(cr, dr, clean_pred, current_pred):
    if cr["design_id"] != dr["design_id"] or cr["messages"][-1] != dr["messages"][-1]:
        raise ValueError("Unmatched design or program")
    clean = oriented_lengths(json.loads(cr["geometry_text"]))
    current = oriented_lengths(json.loads(dr["geometry_text"]))
    if clean.keys() != current.keys():
        raise ValueError("Changed stitch topology")
    answers = evaluate_view(current, parsed(current_pred), write_records(clean, parsed(clean_pred)))
    truth = cr["messages"][-1]["content"][0]["text"]
    cp, graph = decode(truth, cr["geometry_text"])
    dp, _ = decode(truth, dr["geometry_text"])
    cv, dv = valid_seams(cp, graph)[0], valid_seams(dp, graph)[0]
    program = relations(truth)
    rows = {}
    for arm, decisions in answers.items():
        graded = grade(program, cv, dv, decisions)
        row = Counter(graded["counts"])
        row.update({k: int(graded[k]) for k in ("mixed", "mixed_ok", "exact_damage")})
        for key, kind, bad, _, same, flag in graded["seams"]:
            old = answers["v2"].get(key, (None, False))[1]
            if flag != old:
                row[("gained_tp" if flag else "lost_tp") if bad else
                    ("added_fp" if flag else "spared_fp")] += 1
            if kind == "gather" and same:
                # This action keeps the currently observed short edge fixed.
                # The reference uses the program's factor under the same anchor.
                op = decisions[key][0]
                measured, anchor = current[tuple(op[1]), tuple(op[2])]
                reference = program[key][0][3] * anchor
                repaired = op[3] * anchor if flag else measured
                row["action_n"] += 1
                row["action_error_mm"] += abs(repaired - reference)
                row["action_within_3"] += int(abs(repaired - reference) <= 3)
        rows[arm] = dict(row)
    return rows


def summarize(view, rows):
    grouped = defaultdict(list)
    for design, results in rows:
        grouped[design].append(results)
    groups = list(grouped.values())
    rng = np.random.default_rng(20261201)
    draws = rng.integers(len(groups), size=(2000, len(groups)))
    for arm in ARMS:
        total = Counter()
        effects = []
        for group in groups:
            local = Counter()
            for result in group:
                local.update(result[arm])
            effects.append([local["spared_fp"] - local["added_fp"], local["gained_tp"] - local["lost_tp"]])
            total.update(local)
        interval = np.percentile(np.asarray(effects)[draws].sum(axis=1), [2.5, 97.5], axis=0)
        metrics = ("eligible broken tp fp valid_gather valid_gather_correct broken_equal_correct "
                   "mixed mixed_ok exact_damage spared_fp added_fp gained_tp lost_tp action_n action_within_3")
        yield dict(view=view, arm=arm, garments=len(rows), designs=len(groups),
                   **{k: total[k] for k in metrics.split()},
                   fp_saved_lo=interval[0, 0], fp_saved_hi=interval[1, 0],
                   tp_gain_lo=interval[0, 1], tp_gain_hi=interval[1, 1],
                   action_mae_mm=round(total["action_error_mm"] / max(1, total["action_n"]), 4))


def run(root, out, limit):
    out.mkdir(parents=True, exist_ok=False)
    aggregate, protocol, original = [], {}, set()
    for name, clean_dir, view_dir, n in VIEWS:
        cm, cp = read_view(root / clean_dir, n)
        vm, vp = read_view(root / view_dir, n)
        for k in ("ids", "revision", "config_sha256", "adapter_sha256"):
            if cm[k] != vm[k]:
                raise ValueError(f"Different {k}")
        rows = []
        with Path(cm["records"]).open() as clean, Path(vm["records"]).open() as damaged:
            for idx, rid in enumerate(cm["ids"][:limit]):
                cr, dr = json.loads(next(clean)), json.loads(next(damaged))
                if cr["id"] != rid or dr["id"] != rid:
                    raise ValueError("Unexpected record order")
                rows.append((cr["design_id"], score(cr, dr, cp[idx], vp[idx])))
        designs = {d for d, _ in rows}
        if name == "broad":
            original = designs
        elif (name == "sparse" and designs != original) or (name == "replication" and designs & original):
            raise ValueError("Unexpected roster overlap")
        (out / f"{name}.json").write_text(json.dumps(rows))
        protocol[name] = {d: {f: sha(root / d / f) for f in ("batch_protocol.json", "raw.jsonl")}
                          for d in (clean_dir, view_dir)}
        aggregate.extend(summarize(name, rows))
        print(name, len(rows), flush=True)
    (out / "protocol.json").write_text(json.dumps(dict(source=sha(Path(__file__)), limit=limit,
                                                       views=protocol), indent=2))
    with (out / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    run(args.root, args.out, args.limit)
