"""Swap the reported commands independently of the solver on sealed drawings."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from experiments.structure import cross_placement_choice as old
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/placement-execution.md")
STUDY = "placement_execution"
RULES = old.grade.RULES
HEADS = ("free", "direct")
CHOICES = (*HEADS, *RULES)
SOLUTIONS = ("raw", *RULES)
TYPES = ("seam_equal", "ease", "gather")
FIELDS = (
    "verified",
    "t2",
    "full_rule",
    "self_pass",
    "joint",
    "fail_equal",
    "fail_ease",
    "fail_gather",
    "iou_ppm",
    "f1_ppm",
)
METRICS = ("joint", "verified", "t2", "self_pass", "iou_ppm", "f1_ppm")
PAIRS = (
    ("program", "program", "mode", "program"),
    ("mode", "program", "mode", "mode"),
    ("program", "program", "mode", "mode"),
    ("program", "program", "program", "mode"),
    ("program", "mode", "mode", "mode"),
    ("program", "program", "equal", "program"),
    ("program", "program", "raw", "program"),
)


def attach(verification, full, errors):
    satisfied = int(not any(errors))
    return {
        "self_pass": satisfied,
        "full_rule": full,
        "joint": int(verification and full and satisfied),
        **dict(zip(FIELDS[5:8], errors, strict=True)),
    }


def evaluate(entry, scores):
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    instructions = {k: expand(obj, entry["rules"][k]) for k in RULES}
    if any(len(v) != len(p.stitches) or not v for v in instructions.values()):
        raise ValueError("Incomplete requests")
    results = {}
    for method in SOLUTIONS:
        score = scores[method]
        if not score["valid"]:
            raise ValueError("Unexpected failure on prior draws")
        q = p if method == "raw" else restore(p, **entry["solutions"][method]["step"])
        z = {}
        cache = {}
        for k, ops in instructions.items():
            misses = Counter()
            for op in ops:
                token = compact(op)
                if token not in cache:
                    cache[token] = residual(q, op) > 3.0
                if cache[token]:
                    misses[op[0]] += 1
            z[k] = {
                **{w: score[w] for w in ("verified", "t2", "iou_ppm", "f1_ppm")},
                **attach(
                    score["verified"],
                    scores[k]["full_rule"],
                    [misses[t] for t in TYPES],
                ),
            }
        own = z[method if method != "raw" else "equal"]
        if any(own[w] != score[w] for w in ("joint", "full_rule", "self_pass")):
            raise ValueError("Original endpoint drift")
        results[method] = z
    return results


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "grades": old.GRADE,
        "choices": old.CHOICE,
        "prior": old.grade.protocol(paired, refs),
        "draw": old.study.protocol(paired),
        "helpers": signature(
            (
                "free_boundary_lengths",
                "solve_local_seam_graph",
                "repair_rectangular_panels",
            )
        ),
    }


def rows(root, paired, refs, ids):
    archive = old.grade.model.archive
    src = archive.archives(root, paired)
    direct = old.grade.old.verify(root / old.grade.model.STUDY, old.grade.DRAW)
    for row in old.validated(root, paired, refs):
        i = row["rank"]
        if i not in ids:
            continue
        f, proof = archive.source(src, i)
        d = checked(*direct, i)
        if proof != d["input"] or f["rules"] != d["entry"]["rules"]:
            raise ValueError("Inconsistent labels")
        outcomes = {
            name: evaluate(entry, row["scores"][name])
            for name, entry in zip(HEADS, (f, d["entry"]), strict=True)
        }
        yield {
            "rank": i,
            "input": row["input"],
            "results": outcomes,
            "choice": row["blind"],
            **{k: row[k] for k in ("group", "novel", "unseen")},
        }


def decomposition(z):
    p = z["program"]["program"]
    m = z["mode"]["mode"]
    a = z["mode"]["program"]
    diff = p["joint"] - m["joint"]
    delta = p["joint"] - a["joint"]
    if diff > 0 and a["joint"] != a["verified"] * a["self_pass"]:
        raise ValueError("Wrong recovery")
    return {
        "gain": int(diff > 0),
        "loss": int(diff < 0),
        "execution_gain": int(delta > 0),
        "execution_loss": int(delta < 0),
        "attach_only": int(diff > 0 and a["joint"]),
        "verification": int(diff > 0 and not a["verified"] and a["self_pass"]),
        "residual": int(diff > 0 and a["verified"] and not a["self_pass"]),
        "both": int(diff > 0 and not a["verified"] and not a["self_pass"]),
        **{k: int(diff > 0) * a[k] for k in FIELDS[5:8]},
    }


def decision(pairs):
    r = {
        x["metric"]: x
        for x in pairs
        if x["support"] == "all" and x["selector"] == "program" and x["comparison"] == 0
    }
    a = r["joint"]
    gain = int(a["rise"] - a["fall"] >= 5 and a["lo_ppm"] > 0 and a["leave_min"] > 0)
    return {
        "execution": gain,
        "geometry": int(
            gain
            and r["verified"]["lo_ppm"] > 0
            and all(r[k]["delta_ppm"] >= -2000 for k in ("iou_ppm", "f1_ppm"))
        ),
    }


def tables(result):
    counts = []
    pairs = []
    changes = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Cohort drift")
        for choice in CHOICES:
            source = [
                r["results"][choice if choice in HEADS else HEADS[r["choice"][choice]]]
                for r in rows
            ]
            meta = {"support": tag, "selector": choice, "n": n}
            dx = [decomposition(z) for z in source]
            changes.append({**meta, **{k: sum(x[k] for x in dx) for k in dx[0]}})
            values = {}
            for m in SOLUTIONS:
                for k in RULES:
                    v = [r[m][k] for r in source]
                    sums = {t: sum(x[t] for x in v) for t in FIELDS}
                    for t in ("iou_ppm", "f1_ppm"):
                        sums[t] = round(sums[t] / n)
                    counts.append({**meta, "geometry": m, "label": k, **sums})
                    values[m, k] = np.array([[x[t] for t in METRICS] for x in v])
            diff = np.hstack([values[m, k] - values[b, h] for m, k, b, h in PAIRS])
            scale = np.tile(
                [1e6 if k.endswith("_ppm") else 1 for k in METRICS], len(PAIRS)
            )
            ci = cluster([r["group"] for r in rows], diff / scale)
            for j, (col, stat) in enumerate(zip(diff.T, ci, strict=True)):
                a, b = divmod(j, len(METRICS))
                m, k, y, h = PAIRS[a]
                pairs.append(
                    {
                        **meta,
                        "comparison": a,
                        "geometry": m,
                        "label": k,
                        "other_geometry": y,
                        "other_label": h,
                        "metric": METRICS[b],
                        "rise": int((col > 0).sum()),
                        "fall": int((col < 0).sum()),
                        **{
                            u: stat[u]
                            for u in (
                                "groups",
                                "positive",
                                "negative",
                                "max_gain",
                                "leave_min",
                                "equal_ppm",
                                "delta_ppm",
                                "lo_ppm",
                                "hi_ppm",
                            )
                        },
                    }
                )
    return {
        "placement_execution.csv": counts,
        "placement_execution_pairs.csv": pairs,
        "placement_attribution.csv": changes,
        "placement_execution_gate.csv": [decision(pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
