"""Replay identical edits using six lists sealed before any resize was evaluated."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.stats import binomtest
from score_rule_recovery import expected, score
from screen_panel_edits import accepts, lengths
from seam_fragments import signature

from experiments.structure import audit_placement_edits as audit
from experiments.structure import compile_allowances as model
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact, expand

ed = audit.ed
STUDY = model.STUDY + "/grade"
RECEIPT = "e0353a5913b61023e8dd81c3648d42c4c5ced8a1bbbbdd8f278984b4eae3f90f"
TAGS = ("unchanged", "sparse", "conflict", "clipped", "accepted")
METHODS = model.METHODS


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "draw": RECEIPT,
        "model": model.protocol(paired),
        "edit": audit.EDIT,
        "parents": ed.protocol(paired, refs),
        "helpers": signature(
            ("score_rule_recovery", "screen_panel_edits", "cluster_plan_rules")
        ),
    }


def classify(ops, lens, support):
    if not accepts(ops["open"], lens):
        return "unchanged"
    if accepts(ops["anonymous"], lens):
        return "accepted"
    bad = [j for j, o in enumerate(ops["anonymous"]) if not accepts([o], lens)]
    stats = [support[str(j)]["anonymous"] for j in bad]
    if any(n < 20 for n, _, _ in stats):
        return "sparse"
    if any(not bound for _, _, bound in stats):
        return "conflict"
    return "clipped"


def judge(entry, k, case, truth, trace, edits, z):
    obj = entry["drawing"]["geometry"]
    prepared = ed.propose(entry, k)
    if ed.evaluate(prepared, trace["ops"]) != edits:
        raise ValueError("Changed edit")
    ops = {m: expand(obj, case["rules"][m]) for m in METHODS}
    lens = lengths(prepared[0], {p for s in ed.keys(ops["mode"]) for p in s})
    parents = {}
    for m in METHODS:
        full = score(truth, obj["stitches"], ops[m], trace["correspondence"])["all"][
            "full_rule"
        ]
        ok = int(accepts(ops[m], lens))
        parents[m] = {"self_pass": ok, "full_rule": full, "joint": ok * full}
        if m in ("mode", "program") and any(
            parents[m][t] != z[m][t] for t in parents[m]
        ):
            raise ValueError("Wrong initial command list")
    rows = []
    for item, (_, lens) in zip(edits, prepared[2], strict=True):
        a = {
            m: int(not item["zero"] and not item["cut"] and accepts(ops[m], lens))
            for m in METHODS
        }
        if any(a[m] != item["approvals"][m] for m in ("mode", "program")):
            raise ValueError("Original edit changed")
        if (
            not a["mode"] <= a["anonymous"] <= a["direction"] <= a["open"]
            or not a["mode"] <= a["named"] <= a["open"]
        ):
            raise ValueError("Nonmonotone list")
        tag = (
            classify(ops, lens, case["support"])
            if not a["mode"] and (a["open"] or a["program"])
            else ""
        )
        rows.append({"approvals": a, "allowed": item["allowed"], "reason": tag})
    return {"parents": parents, "edits": rows}


def rows(root, paired, refs, ids):
    old = ed.prev.old
    src = old.grade.model.archive.archives(root, paired)
    verify = old.grade.old.verify
    direct = verify(root / old.grade.model.STUDY, old.grade.DRAW)
    archives = []
    for name, h, stamp in [
        (model.STUDY, RECEIPT, model.protocol(paired)),
        (ed.STUDY, audit.EDIT, ed.protocol(paired, refs)),
        (ed.prev.STUDY, ed.RECEIPT, ed.prev.protocol(paired, refs)),
    ]:
        if read(root / name / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
        archives.append(verify(root / name, h))
    truth = ed.cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        d, x, y = [checked(*a, i) for a in archives]
        if (
            not d["input"] == y["input"] == direct[1][key]
            or x["input"] != archives[2][1][key]
            or x["group"] != y["group"]
        ):
            raise ValueError("Unpaired case")
        result = {}
        cache = {}
        for k in ed.N:
            head = y["choice"][k]
            z = y["results"][ed.prev.HEADS[head]][k]
            if bool(z["mode"]["verified"]) != (k in x["edits"]):
                raise ValueError("Eligibility drift")
            if k not in x["edits"]:
                continue
            if head not in cache:
                entry = (
                    checked(*direct, i)["entry"]
                    if head
                    else old.grade.model.archive.source(src, i)[0]
                )
                if any(entry["rules"][m] != d["rules"][m] for m in ("mode", "program")):
                    raise ValueError("Different source")
                pair = ed.reference(truth[i - 1])
                b, tr, _ = ed.grade(entry["drawing"], *pair, None)
                if not b["complete"]:
                    raise ValueError("Wrong reference")
                cache[head] = entry, expected(*pair), tr
            entry, labels, tr = cache[head]
            result[k] = judge(entry, k, d, labels, tr, x["edits"][k], z)
        counts = {"candidates": len(d["support"])}
        for t in model.CONTEXT:
            stats = [v[t] for v in d["support"].values()]
            counts[t + "_supported"] = sum(v > 0 for _, _, v in stats)
            counts[t + "_sparse"] = sum(n < 20 for n, _, _ in stats)
            counts[t + "_clipped"] = sum(
                0 < v[t][2] < d["rules"]["open"][int(j)][2]
                for j, v in d["support"].items()
            )
        yield {
            "rank": i,
            "group": y["group"],
            "input": [a[1][key] for a in archives],
            "scores": result,
            "counts": counts,
        }


def signs(groups, net, size):
    totals = Counter()
    for g, x, n in zip(groups, net, size, strict=True):
        totals[compact(g)] += Fraction(int(x), int(n))
    better = sum(t < 0 for t in totals.values())
    worse = sum(t > 0 for t in totals.values())
    p = binomtest(better, better + worse).pvalue if better + worse else 1.0
    return {
        "improved": better,
        "harmed": worse,
        "sign_ppm": round(1e6 * p),
        "significant": int(p < 0.05),
    }


def decision(scores, pairs):
    totals = {r["method"]: r for r in scores if r["parent"] == "mode"}
    a, b = totals["anonymous"], totals["mode"]
    v = next(r for r in pairs if r["parent"] == "mode" and r["control"] == "mode")
    keep = int(
        a["false"] <= b["false"]
        and v["better"] >= 5
        and v["hi_ppm"] < 0
        and a["joint"] >= b["joint"]
    )
    return {
        "advance": keep,
        "consistent": int(keep and v["significant"] and v["improved"] > v["harmed"]),
    }


def tables(result):
    scores = []
    pairs = []
    reasons = []
    for k, n in ed.N.items():
        good = [r for r in result if k in r["scores"]]
        if len(good) != n:
            raise ValueError("Wrong denominator")
        data = [v["scores"][k] for v in good]
        flat = [e for v in data for e in v["edits"]]
        groups = [v["group"] for v in good]
        size = np.asarray([len(v["edits"]) for v in data])
        errs = {}
        for m in METHODS:
            vals = np.asarray([ed.counts(v["edits"], m) for v in data])
            errs[m] = vals[:, 2]
            scores.append(
                {
                    "parent": k,
                    "method": m,
                    "scheduled": len(result),
                    "parents": n,
                    "attempts": len(flat),
                    "allowed": sum(e["allowed"] for e in flat),
                    **{
                        t: sum(v["parents"][m][t] for v in data)
                        for t in ("self_pass", "full_rule", "joint")
                    },
                    **{
                        t: int(col.sum())
                        for t, col in zip(ed.METRICS, vals.T, strict=True)
                    },
                    "error_ppm": round(1e6 * np.mean(errs[m] / size)),
                }
            )
        controls = [m for m in METHODS if m != "anonymous"]
        delta = np.column_stack([errs["anonymous"] - errs[m] for m in controls])
        ci = cluster(groups, delta / size[:, None])
        for m, col, z in zip(controls, delta.T, ci, strict=True):
            pairs.append(
                {
                    "parent": k,
                    "control": m,
                    "better": int(sum(col < 0)),
                    "worse": int(sum(col > 0)),
                    **signs(groups, col, size),
                    **{w: z[w] for w in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
        for m in ("program", "open"):
            changes = [
                e for e in flat if e["approvals"][m] and not e["approvals"]["mode"]
            ]
            for correct in (1, 0):
                subset = [e for e in changes if e["allowed"] == correct]
                causes = Counter(e["reason"] for e in subset)
                if set(causes) - set(TAGS):
                    raise ValueError("Missing explanation")
                reasons.append(
                    {
                        "parent": k,
                        "method": m,
                        "correct": correct,
                        "extra": len(subset),
                        **{t: causes[t] for t in TAGS},
                    }
                )
    coverage = {k: sum(v["counts"][k] for v in result) for k in result[0]["counts"]}
    return {
        "compiled_scores.csv": scores,
        "compiled_pairs.csv": pairs,
        "compiled_changes.csv": reasons,
        "compiled_support.csv": [coverage],
        "compiled_gate.csv": [decision(scores, pairs)],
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
