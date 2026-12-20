"""Measure partner order, instructions and named endpoint changes on both inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import assist_join_counts as aid
from experiments.structure import evaluate_walk as base
from experiments.structure import execute_neighbors as execute
from sewable.gen.stitch_program import compact

STUDY = execute.STUDY
LEVELS = aid.LEVELS
ARMS = {
    "image": ("predicted", "bundles", "coupled", *execute.model.MODES),
    "assisted": ("mask", *execute.model.MODES),
}


def errors(graph, target, original):
    def links(t):
        return {u: (v, f) for a, b, f in t[1] for u, v in ((a, b), (b, a))}

    y = links(target)
    b = links(original)
    v = links(graph)
    both = v.keys() & y.keys()
    same = v.keys() == y.keys()
    bad = [k for k in both if v[k][0] != y[k][0]]
    wrong = sum(v[k][0][0] != y[k][0][0] for k in bad)
    bit = sum(v[k][0] == y[k][0] and v[k][1] != y[k][1] for k in both)
    return {
        "same_mask": int(same),
        "wrong_partner": int(same and bool(bad)),
        "wrong_panel": int(same and wrong > 0),
        "flip_only": int(same and not bad and bit > 0),
        "partner_ends": len(bad),
        "panel_ends": wrong,
        "flip_ends": bit,
        "absent": len(y.keys() - v.keys()),
        "extra": len(v.keys() - y.keys()),
        "correct": sum(v[k] == y[k] for k in both),
        "total": len(y),
        "positions_changed": int(b.keys() != v.keys()),
        "pairing_changed": int(v != b),
        "changed_with_same_mask": int(b.keys() == v.keys() and v != b),
    }


def decision(s):
    def beats(tag, mode, k, margin):
        return all(
            s[mode, tag, "neighbor"][k] >= s[mode, tag, m][k] + margin
            for m in ARMS[mode]
            if m not in ("bundles", "coupled", "neighbor")
        )

    a = s["image", "all", "neighbor"]
    success = (
        beats("all", "image", "oriented", 10)
        and beats("novel", "image", "oriented", 1)
        and a["full"] >= s["image", "all", "predicted"]["full"]
    )
    assisted = beats("novel", "assisted", "oriented", 5)
    promote = success and all(
        a[k] >= s["image", "all", "bundles"][k] for k in ("oriented", "full")
    )
    return {"image": int(success), "assisted": int(assisted), "promote": int(promote)}


def rows(root, paired, refs, ids):
    folder = root / STUDY
    prev = root / execute.draw.STUDY
    masks = root / aid.STUDY
    files = {
        m: read(folder / m / "all/done.json")["files"] for m in ("execute", "assisted")
    }
    original = execute.check(prev / "execute", execute.PREV)
    grades = execute.check(prev / "grade", aid.RECEIPT)
    archived = execute.check(masks, execute.ASSIST)
    truth = cohort(paired, refs)
    for i in ids:
        e = checked(prev / "execute", original, i)
        g = checked(prev / "grade", grades, i)
        r = checked(masks, archived, i)
        t = truth[i - 1]
        target = structure(json.loads(t["geometry_text"]))
        ordered = rings(annotated(target, truth=expected(*reference(t))), True)
        scores = {}
        details = {}
        for mode, arms in ARMS.items():
            src = "execute" if mode == "image" else mode
            row = checked(folder / src, files[src], i)
            if (
                e["input"] != row["input"]
                or r["input"] != grades[f"case_{i:03d}.json"]
                or g["input"] != original[f"case_{i:03d}.json"]
            ):
                raise ValueError("Changed cohort")
            prevplans, ref = (
                (e["plans"], g["scores"])
                if mode == "image"
                else (r["plans"], r["scores"])
            )
            inp = named(prevplans[arms[0]])
            scores[mode] = {}
            details[mode] = {}
            for m in arms:
                new = m in execute.model.MODES
                p = (row["plans"] if new else prevplans)[m]
                s = aid.score(p, target, ordered, e["plans"]["typed"]["actions"])
                if not new and any(ref[m][k] != v for k, v in s.items()):
                    raise ValueError("Baseline replay mismatch")
                if new and s["valid"] and s["incidence"] != ref[arms[0]]["incidence"]:
                    raise ValueError("Graph changed")
                graph = named(p) if s["valid"] else ({}, [])
                if (
                    new
                    and s["valid"]
                    and mode == "assisted"
                    and aid.compare(graph)[:5] != aid.compare(target)[:5]
                ):
                    raise ValueError("Wrong diagnostic support")
                scores[mode][m] = s
                details[mode][m] = errors(graph, target, inp)
        yield {
            "rank": i,
            "input": {k: f[f"case_{i:03d}.json"] for k, f in files.items()},
            "scores": scores,
            "detail": details,
            **{k: g[k] for k in ("group", "novel", "unseen")},
        }


def tables(result):
    summary = {}
    details = []
    pairs = []
    for tag, n in SUPPORT.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing evidence")
        for mode, arms in ARMS.items():
            values = {}
            for m in arms:
                records = [r["scores"][mode][m] for r in sub]
                prefix = {"support": tag, "input": mode, "method": m, "n": n}
                summary[mode, tag, m] = {**prefix, **aid.grade.totals(records)}
                details.append(
                    {**prefix, **aid.grade.totals([r["detail"][mode][m] for r in sub])}
                )
                values[m] = np.array([[v[k] for k in LEVELS] for v in records])
            for m in arms:
                if m == "neighbor":
                    continue
                diff = values["neighbor"] - values[m]
                cis = cluster([r["group"] for r in sub], diff)
                for k, col, ci in zip(LEVELS, diff.T, cis, strict=True):
                    pairs.append(
                        {
                            "support": tag,
                            "input": mode,
                            "baseline": m,
                            "metric": k,
                            "gain": int((col > 0).sum()),
                            "loss": int((col < 0).sum()),
                            **{
                                q: ci[q]
                                for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                            },
                        }
                    )
    return {
        "neighbor_scores.csv": list(summary.values()),
        "neighbor_detail.csv": details,
        "neighbor_pairs.csv": pairs,
        "neighbor_gate.csv": [decision(summary)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = root / STUDY
    for s in ("execute", "assisted"):
        base.check(folder / s, "all")
        if len(read(folder / s / "all/done.json")["files"]) != 500:
            raise ValueError("Incomplete generation")
    blind = digest(folder / "execute/all/done.json")
    source = execute.protocol(paired)
    if (
        read(folder / "execute/protocol.json") != source
        or read(folder / "assisted/protocol.json") != {**source, "blind": blind}
        or read(root / execute.draw.STUDY / "grade/protocol.json")["references"]
        != digest(refs)
        or first
        and published
    ):
        raise ValueError("Protocol changed")
    out = folder / "grade"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "blind": blind,
        "assistance": digest(folder / "assisted/all/done.json"),
        "prior": aid.RECEIPT,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "helpers": digest(Path(aid.grade.__file__)),
    }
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
