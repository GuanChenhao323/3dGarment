"""Fresh correspondence and control swaps for the blind per-panel choice."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output

from experiments.structure import cross_placement_choice as earlier
from experiments.structure import grade_position_drawings as grade
from experiments.structure import panel_source_choice as model
from sewable.gen.stitch_program import compact

base = model.base
STUDY = model.STUDY + "/grade"
DRAW = "a4a7626274ed0d7123be0ab1c03177fc605b58c7dcc4522833e55da084739270"
RULES = model.RULES
METRICS = (
    "joint",
    "verified",
    "full_rule",
    "complete",
    "self_pass",
    "t2",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "reading": digest(Path(grade.__file__)),
        "predict": model.protocol(paired),
        "draw": DRAW,
        "old": earlier.GRADE,
        "reference": earlier.grade.protocol(paired, refs),
    }


def rows(root, paired, refs, ids):
    src = model.sources(root, paired)
    pred = earlier.grade.old.verify(root / model.STUDY, DRAW)
    if read(pred[0] / "protocol.json") != model.protocol(paired):
        raise ValueError("Source drift")
    truth = cohort(paired, refs)
    for row in earlier.validated(root, paired, refs):
        i = row["rank"]
        if i not in ids:
            continue
        entries, heads, files = model.case(src, i)
        rec = checked(*pred, i)
        if rec["input"] != files or row["input"] != files[0]:
            raise ValueError("Broken provenance")
        ref = truth[i - 1]
        results = {}
        proof = {}
        outcome = {}
        for name in RULES:
            proposal = rec["proposals"][name]
            head = proposal["head"]
            if head != heads[name] or row["blind"][name] != head:
                raise ValueError("Selector drift")
            prev = row["scores"][earlier.grade.HEADS[head]]
            results["whole_" + name] = prev
            active = prev
            trials = proposal["attempts"]
            info = {k: proposal[k] for k in ("accepted", "truncated", "reason")}
            info.update(tried=len(trials), raw_um=0)
            for v in ("cut", "residual", "solver_failed", "relation_rejected", "ok"):
                info[v] = sum(t["verdict"] == v for t in trials)
            if sum(
                info[v]
                for v in ("cut", "residual", "solver_failed", "relation_rejected", "ok")
            ) != len(trials) or info["ok"] != int(info["accepted"]):
                raise ValueError("Unknown verdict")
            if info["accepted"]:
                entry = proposal["entry"]
                obj = entry["drawing"]["geometry"]
                raw = [x["drawing"]["geometry"] for x in entries]
                if (
                    model.combine(raw, trials[-1]["bits"]) != obj
                    or entry["rules"] != entries[head]["rules"]
                    or entry["solutions"][name] != trials[-1]["solution"]
                    or prev[name]["joint"]
                ):
                    raise ValueError("Corrupt switch")
                info["raw_um"] = round(
                    1000
                    * displacement(
                        *(
                            parse_output(compact(o), "geometry")[0]
                            for o in (raw[head], obj)
                        )
                    )
                )
                exact = int(
                    grade.old.contour_key(*grade.old.structure(obj))
                    == grade.old.contour_key(
                        *grade.old.structure(json.loads(ref["geometry_text"]))
                    )
                )
                active, proof[name] = grade.evaluate(entry, ref, exact)
                if not active[name]["self_pass"] or active[name]["t1_fail"]:
                    raise ValueError("Failed blind acceptance")
            results["mix_" + name] = active
            outcome[name] = info
        yield {
            "rank": i,
            "input": pred[1][f"case_{i:03d}.json"],
            "scores": results,
            "proof": proof,
            "outcome": outcome,
            **{k: row[k] for k in ("group", "unseen", "novel")},
        }


def tables(rows):
    totals = []
    search = []
    intervals = []
    for scope, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        group = [r for r in rows if scope == "all" or r[scope]]
        if len(group) != n:
            raise ValueError("Coverage drift")
        for name in RULES:
            a = [r["outcome"][name] for r in group]
            search.append(
                {
                    "scope": scope,
                    "rule": name,
                    "n": n,
                    **{
                        k: sum(x["reason"] == k for x in a)
                        for k in (
                            "already",
                            "rejection",
                            "none",
                            "exhausted",
                            "accepted",
                        )
                    },
                    **{
                        k: sum(x[k] for x in a)
                        for k in (
                            "tried",
                            "truncated",
                            "cut",
                            "residual",
                            "solver_failed",
                            "relation_rejected",
                        )
                    },
                    "max_raw_um": max(x["raw_um"] for x in a),
                }
            )
            for prefix in ("whole_", "mix_"):
                tag = prefix + name
                for execute in ("raw", *RULES):
                    z = [r["scores"][tag][execute] for r in group]
                    v = {k: sum(x[k] for x in z) for k in grade.FIELDS}
                    for k in ("iou_ppm", "f1_ppm"):
                        v[k] = round(v[k] / n)
                    v["peak_um"] = max(x["peak_um"] for x in z)
                    totals.append(
                        {
                            "scope": scope,
                            "selector": tag,
                            "execute": execute,
                            "n": n,
                            **v,
                        }
                    )
    contrasts = [("mix_" + k, "whole_" + k, k) for k in RULES] + [
        ("mix_program", "mix_" + k, "program") for k in ("equal", "mode")
    ]
    for new, old, execute in contrasts:
        diff = np.array(
            [
                [
                    z["scores"][new][execute][k] - z["scores"][old][execute][k]
                    for k in METRICS
                ]
                for z in rows
            ]
        )
        stats = cluster(
            [z["group"] for z in rows],
            diff * np.array([1e-6 if k.endswith("_ppm") else 1 for k in METRICS]),
        )
        for k, x, ci in zip(METRICS, diff.T, stats, strict=True):
            intervals.append(
                {
                    "selector": new,
                    "control": old,
                    "execute": execute,
                    "metric": k,
                    "increased": int(sum(x > 0)),
                    "decreased": int(sum(x < 0)),
                    **{f: ci[f] for f in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    all_program = {
        x["selector"]: x
        for x in totals
        if x["scope"] == "all" and x["execute"] == "program"
    }
    p = all_program["mix_program"]
    b = all_program["whole_program"]
    ci = {
        x["metric"]: x
        for x in intervals
        if x["selector"] == "mix_program" and x["control"] == "whole_program"
    }
    if b["joint"] != 86:
        raise ValueError("Lost baseline")
    gate = {
        "gain": p["joint"] - b["joint"],
        "advance": int(
            p["joint"] >= 91
            and ci["joint"]["lo_ppm"] > 0
            and p["verified"] >= b["verified"]
            and p["t1_fail"] <= b["t1_fail"]
            and min(ci[k]["delta_ppm"] for k in ("iou_ppm", "f1_ppm")) >= -2000
        ),
        "advantage": int(
            p["joint"]
            >= 5 + max(all_program[k]["joint"] for k in ("mix_mode", "mix_equal"))
        ),
    }
    return {
        "panel_source_scores.csv": totals,
        "panel_source_search.csv": search,
        "panel_source_pairs.csv": intervals,
        "panel_source_gate.csv": [gate],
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
        if i % 25 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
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
