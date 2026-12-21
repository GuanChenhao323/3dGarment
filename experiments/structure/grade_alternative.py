"""Evaluate two pre-existing coordinate heads with the same generated program."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from solve_local_seam_graph import residual

from experiments.structure import check_contact_drawings as audit
from experiments.structure import draw_alternative as model
from experiments.structure import evaluate_walk as base
from sewable.eval.metrics import panel_iou_cd
from sewable.gen.stitch_program import compact, expand

DRAW = "d207ae5d918e953e74b2232b57cf6cab561e01cd7c31bdeba4a1454f93f75ba9"
STUDY = model.STUDY + "/grade"
old = model.archive.old
grade = old.grade
RULES = model.archive.RULES
HEADS = ("free", "direct", "select")
METRICS = (*grade.METRICS, "self_pass")
PAIRS = (
    [(m, k, "free", k) for m in HEADS[1:] for k in RULES]
    + [("direct", "raw", "free", "raw")]
    + [(m, "program", m, k) for m in HEADS for k in ("mode", "equal")]
)
GROUPS = {
    "all": 500,
    "common": 78,
    "miss": 13,
    "unmatched": 10,
    "novel": 42,
    "unseen": 111,
}


def indicators(r):
    flags = {k: (0, 0) for k in RULES}
    if r["drawing"]["status"] != "ok":
        return flags
    g = r["drawing"]["geometry"]
    p = parse_output(compact(g), "geometry")[0]
    cache = {}
    for k in RULES:
        sol = r["solutions"][k]
        if sol["status"] != "ok":
            continue
        ops = expand(g, r["rules"][k])
        key = compact([sol, ops])
        if key not in cache:
            q = restore(p, **sol["step"])
            ok = int(bool(ops) and all(residual(q, o) <= 3 for o in ops))
            cache[key] = ok, int(ok and not failures(q))
        flags[k] = cache[key]
    return flags


def policy(f, d):
    return {k: int(not f[k][0] and d[k][1]) for k in RULES}


def mapping(r, gt):
    p = parse_output(compact(r["drawing"]["geometry"]), "geometry")[0]
    return {u: v for u, v, _ in panel_iou_cd(p, gt)["matching"]["pairs"]}


def rows(root, paired, refs, ids):
    folder = root / model.STUDY
    if read(folder / "protocol.json") != model.stamp(paired):
        raise ValueError("Changed weights")
    new = old.verify(folder, DRAW)
    src = model.archive.archives(root, paired)
    truth = cohort(paired, refs)
    for a in audit.validated(root, paired, refs):
        i = a["rank"]
        if i not in ids:
            continue
        free, files = model.archive.source(src, i)
        rec = checked(*new, i)
        d = rec["entry"]
        if rec["input"] != files:
            raise ValueError("Unpaired drawings")
        if d["drawing"]["status"] == "ok" and (
            d["rules"] != free["rules"]
            or not model.same_boundary(
                d["drawing"]["geometry"], free["drawing"]["geometry"]
            )
        ):
            raise ValueError("Changed instructions")
        fflag, dflag = indicators(free), indicators(d)
        choose = policy(fflag, dflag)
        ref = truth[i - 1]
        exact = a["discrete"]["coupled"]["exact"]
        alt, proof = grade.evaluate(d, ref, exact)
        original = a["scores"]["coupled"]
        for flags, s in ((fflag, original), (dflag, alt)):
            old.check(s, exact)
            for k in RULES:
                expected = (
                    s[k]["self_pass"],
                    int(s[k]["self_pass"] and not s[k]["t1_fail"]),
                )
                if flags[k] != expected:
                    raise ValueError("Blind acceptance mismatch")
        scores = {
            "free": original,
            "direct": alt,
            "select": {k: alt[k] if choose[k] else original[k] for k in RULES},
        }
        z = original["program"]
        common = a["discrete"]["coupled"]["common"]
        unmatched = int(common and not z["complete"])
        change = 0
        if unmatched and d["drawing"]["status"] == "ok":
            gt, _ = reference(ref)
            before, after = mapping(free, gt), mapping(d, gt)
            change = int(before != after)
            proof.update(old_map=before, new_map=after)
        yield {
            "rank": i,
            "input": new[1][f"case_{i:03d}.json"],
            "scores": scores,
            "choice": choose,
            "proof": proof,
            "group": a["group"],
            "common": common,
            "miss": int(common and z["complete"] and not z["t2"]),
            "unmatched": unmatched,
            "changed": change,
            "novel": a["novel"],
            "unseen": a["unseen"],
        }


def decision(s, pool):
    a, b = [s["all", m, "program"] for m in ("free", "select")]
    return {
        "adopt": int(
            b["joint"] >= a["joint"] + 5
            and b["verified"] >= a["verified"]
            and b["t1_fail"] <= a["t1_fail"]
            and all(b[k] >= a[k] - 2000 for k in ("iou_ppm", "f1_ppm"))
        ),
        "opportunity": int(pool["all", "program"]["joint"] >= a["joint"] + 5),
    }


def tables(result):
    totals = {}
    pairs = []
    pool = {}
    for tag, n in GROUPS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Cohort drift")
        values = {}
        for m in HEADS:
            for k in RULES if m == "select" else grade.CONTROLS:
                t = [r["scores"][m][k] for r in rows]
                v = {w: sum(x[w] for x in t) for w in grade.FIELDS}
                v["peak_um"] = max(x["peak_um"] for x in t)
                for w in ("iou_ppm", "f1_ppm"):
                    v[w] = round(v[w] / n)
                totals[tag, m, k] = {
                    "support": tag,
                    "method": m,
                    "rule": k,
                    "n": n,
                    "switched": sum(r["choice"][k] for r in rows)
                    if m == "select"
                    else 0,
                    **v,
                }
                values[m, k] = np.array([[x[w] for w in METRICS] for x in t])
        for k in RULES:
            stats = {}
            for w in ("complete", "t2", "verified", "joint", "exact_joint"):
                stats[w] = sum(
                    max(r["scores"][m][k][w] for m in HEADS[:2]) for r in rows
                )
            pool[tag, k] = {
                "support": tag,
                "rule": k,
                "n": n,
                "changed_on_unmatched": sum(r["changed"] for r in rows),
                **stats,
            }
        for m, k, b, h in PAIRS:
            diff = values[m, k] - values[b, h]
            scale = np.array([1e6 if w.endswith("_ppm") else 1 for w in METRICS])
            ci = cluster([r["group"] for r in rows], diff / scale)
            for metric, col, stat in zip(METRICS, diff.T, ci, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "rule": k,
                        "baseline": b,
                        "other_rule": h,
                        "metric": metric,
                        "rise": int((col > 0).sum()),
                        "fall": int((col < 0).sum()),
                        **{
                            w: stat[w]
                            for w in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "placement_scores.csv": list(totals.values()),
        "placement_pairs.csv": pairs,
        "placement_pool.csv": list(pool.values()),
        "placement_gate.csv": [decision(totals, pool)],
    }


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "archive": audit.FULL,
        "baseline": audit.replay.protocol(paired, refs),
        "source": model.stamp(paired),
        "refs": digest(refs),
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
