"""Compare compiled projections and attachments with independent S29 scores."""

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
from score_coupled_images import cohort
from score_stitch_program import parse_output
from screen_panel_edits import accepts
from stitch_topology import contour_key, structure

from experiments.structure import evaluate_walk as base
from experiments.structure import project_allowances as sp
from sewable.gen.stitch_program import compact, expand

old = sp.old
prior = sp.prior
verify = old.grade.old.verify
STUDY = sp.STUDY + "/grade"
DRAW = "e624bf2ad47ae0fbe382fac0db0cd642cbfd15daa33d1be77483ec73bb3d72d6"
EDITS = "44d8c7fbfe2e0e36a347ff68255a90560ce8c00847cca95217152853ce3cf00d"
METRICS = ("joint", "verified", "t2", "t1_fail", "self_pass", "iou_ppm", "f1_ppm")
PAIRS = (
    ("anonymous", "mode"),
    ("anonymous", "program"),
    ("anonymous", "direction"),
    ("anonymous", "attach"),
    ("open", "mode"),
    ("direction", "mode"),
    ("named", "mode"),
)
TAGS = {"all": 500, "unseen": 111, "novel": 42}


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "edits": EDITS,
        "projection": sp.protocol(paired),
        "controls": prior.protocol(paired, refs),
    }


def moved(a, b):
    return int(
        any(
            not np.allclose(e.pts, f.pts, atol=1e-7, rtol=0)
            for k, v in a.panels.items()
            for e, f in zip(v.edges, b.panels[k].edges, strict=True)
        )
    )


def one(entry, codes, solution, ref, baseline):
    obj = entry["drawing"]["geometry"]
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    alt = {
        **entry,
        "rules": {**entry["rules"], "program": codes},
        "solutions": {**entry["solutions"], "program": solution},
    }
    results, proof = old.grade.grade.evaluate(alt, ref, exact)
    if results["mode"] != baseline:
        raise ValueError("Changed coordinates or independent reference")
    return results["program"], proof


def symmetry(entry, codes, choices, edits):
    g = entry["drawing"]["geometry"]
    pairs = prior.model.neighborhoods(g)
    symmetric = {
        int(j) for j in choices["support"] if pairs[int(j)][0] == pairs[int(j)][1]
    }
    if any(choices["support"][str(j)]["anonymous"][1] for j in symmetric):
        raise ValueError("Ambiguous direction retained")
    out = Counter(candidates=len(choices["support"]), symmetric=len(symmetric))
    if "mode" in edits["scores"]:
        v = edits["scores"]["mode"]["edits"]
        if any(e["reason"] == "conflict" for e in v):
            ops = expand(g, codes["anonymous"])
            for e, (_, lens) in zip(v, prior.ed.propose(entry, "mode")[2], strict=True):
                if e["reason"] != "conflict":
                    continue
                tag = "correct" if e["allowed"] else "wrong"
                out[tag] += 1
                out[tag + "_symmetric"] += int(
                    any(not accepts([ops[j]], lens) for j in symmetric)
                )
    return dict(out)


def rows(root, paired, refs, ids):
    src = sp.sources(root, paired)
    new = verify(root / sp.STUDY, DRAW)
    grades = verify(root / prior.STUDY, EDITS)
    prior_cases = verify(root / prior.ed.prev.STUDY, prior.ed.RECEIPT)
    if read(new[0] / "protocol.json") != sp.protocol(paired) or read(
        grades[0] / "protocol.json"
    ) != prior.protocol(paired, refs):
        raise ValueError("Changed protocol")
    truth = cohort(paired, refs)
    for row in old.validated(root, paired, refs):
        i = row["rank"]
        if i not in ids:
            continue
        key = f"case_{i:03d}.json"
        head, entry, codes, proof = sp.case(src, i)
        r = checked(*new, i)
        e = checked(*grades, i)
        y = checked(*prior_cases, i)
        c = checked(*src[1][0], i)
        if (
            r["input"] != proof
            or not r["head"] == head == row["blind"]["mode"]
            or row["input"] != proof[2]
            or e["input"][0] != proof[0]
            or e["input"][2] != prior_cases[1][key]
        ):
            raise ValueError("Unpaired archive")
        solutions = sp.resolve(entry, codes, r)
        h = old.grade.HEADS[head]
        earlier = row["scores"][h]
        attached = y["results"][h]["mode"]
        obj = entry["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        q = restore(p, **solutions["mode"]["step"])
        lens = prior.ed.lengths(q, {tuple(v) for s in obj["stitches"] for v in s[:2]})
        scores = {}
        traces = {}
        for m, t in r["owners"].items():
            if t in earlier:
                a = earlier[t]
            else:
                if t not in traces:
                    traces[t] = one(
                        entry, codes[t], solutions[t], truth[i - 1], earlier["mode"]
                    )
                a = traces[t][0]
            ok = int(accepts(expand(obj, codes[m]), lens))
            same = int(ok and earlier["mode"]["verified"] and a["full_rule"])
            if t in attached and (same, ok) != (
                attached[t]["joint"],
                attached[t]["self_pass"],
            ):
                raise ValueError("Cross-score drift")
            if (
                "mode" in e["scores"]
                and m != "equal"
                and same != e["scores"]["mode"]["parents"][m]["joint"]
            ):
                raise ValueError("S33 drift")
            changed = int(codes[m] != codes["mode"])
            move = (
                moved(q, restore(p, **solutions[m]["step"]))
                if changed and a["valid"]
                else 0
            )
            scores[m] = {
                **{k: a[k] for k in FIELDS[:-4]},
                "changed": changed,
                "moved": move,
                "attached": same,
                "satisfied": ok,
            }
        scores["attach"] = {
            **scores["mode"],
            "attached": scores["anonymous"]["attached"],
            "satisfied": scores["anonymous"]["satisfied"],
            "joint": scores["anonymous"]["attached"],
            "self_pass": scores["anonymous"]["satisfied"],
            "full_rule": scores["anonymous"]["full_rule"],
            "changed": scores["anonymous"]["changed"],
        }
        yield {
            "rank": i,
            "input": new[1][key],
            "scores": scores,
            "traces": {m: v[1] for m, v in traces.items()},
            "symmetry": symmetry(entry, codes, c, e),
            "head": head,
            **{k: row[k] for k in ("unseen", "novel", "group")},
        }


FIELDS = (
    "valid",
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "complete",
    "t2",
    "verified",
    "t1_fail",
    "self_pass",
    "full_rule",
    "joint",
    "peak_um",
    "iou_ppm",
    "f1_ppm",
    "changed",
    "moved",
    "attached",
    "satisfied",
)


def decision(pairs):
    stats = {
        (a["control"], a["metric"]): a
        for a in pairs
        if a["support"] == "all" and a["method"] == "anonymous"
    }
    v = stats["attach", "joint"]
    passed = int(v["rise"] - v["fall"] >= 5 and v["lo_ppm"] > 0 and v["leave_min"] > 0)
    return {
        "execution": passed,
        "geometry": int(
            passed
            and stats["mode", "verified"]["lo_ppm"] > 0
            and stats["mode", "t1_fail"]["delta_ppm"] <= 0
            and all(
                stats["mode", k]["delta_ppm"] >= -2000 for k in ("iou_ppm", "f1_ppm")
            )
        ),
    }


def tables(result):
    scores = []
    pairs = []
    for t, n in TAGS.items():
        group = [r for r in result if t == "all" or r[t]]
        if len(group) != n:
            raise ValueError("Denominator changed")
        values = {}
        for m in (*sp.METHODS, "attach"):
            z = [r["scores"][m] for r in group]
            v = {k: sum(a[k] for a in z) for k in FIELDS}
            v["peak_um"] = max(a["peak_um"] for a in z)
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(v[k] / n)
            scores.append(
                {
                    "support": t,
                    "method": m,
                    "n": n,
                    "direct": sum(r["head"] for r in group),
                    **v,
                }
            )
            values[m] = np.array([[a[k] for k in METRICS] for a in z])
        delta = np.hstack([values[m] - values[b] for m, b in PAIRS])
        scale = np.tile([1e6 if k.endswith("_ppm") else 1 for k in METRICS], len(PAIRS))
        ci = cluster([r["group"] for r in group], delta / scale)
        for j, (x, a) in enumerate(zip(delta.T, ci, strict=True)):
            c, d = divmod(j, len(METRICS))
            m, b = PAIRS[c]
            pairs.append(
                {
                    "support": t,
                    "method": m,
                    "control": b,
                    "metric": METRICS[d],
                    "rise": int(sum(x > 0)),
                    "fall": int(sum(x < 0)),
                    **{
                        k: a[k]
                        for k in (
                            "groups",
                            "positive",
                            "negative",
                            "leave_min",
                            "delta_ppm",
                            "lo_ppm",
                            "hi_ppm",
                        )
                    },
                }
            )
    diag = {
        k: sum(r["symmetry"].get(k, 0) for r in result)
        for k in (
            "candidates",
            "symmetric",
            "correct",
            "correct_symmetric",
            "wrong",
            "wrong_symmetric",
        )
    }
    return {
        "allowance_projection.csv": scores,
        "allowance_pairs.csv": pairs,
        "allowance_symmetry.csv": [diag],
        "allowance_gate.csv": [decision(pairs)],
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
