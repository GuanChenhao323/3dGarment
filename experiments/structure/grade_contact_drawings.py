"""Evaluate the paired projections with a common failure denominator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import draw_contact_programs as study
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_position_drawings as grade
from sewable.gen.stitch_program import compact

DRAW = "e187ed0f07b058bf2baab6e12311a14b993289b84be06a0562145e95e3fc316b"
LABELS = "54752d056ff46297ec5dd2168603b43398b483974704f2b2258fc243b1ce94bc"


def archives(root, paired, refs):
    folder = root / study.STUDY
    old = study.previous
    paths = (
        (folder / "draw", DRAW),
        (folder / "grade", LABELS),
        (root / grade.STUDY / "geometry", old.ORIGINAL),
        (root / old.study.STUDY / "geometry", old.ADDED),
    )
    if read(paths[0][0] / "protocol.json") != study.stamp(paired) or any(
        read(path / "protocol.json")["refs"] != digest(refs) for path, _ in paths[1:]
    ):
        raise ValueError("Reference or drawing drift")
    return [old.verify(*pair) for pair in paths]


def rows(root, paired, refs, ids):
    inputs = study.sources(root, paired)
    sources = archives(root, paired, refs)
    truth = cohort(paired, refs)
    for i in ids:
        owners, codes, items, cached = study.load(inputs, i)
        d, g, old, add = [checked(*v, i) for v in sources]
        key = f"case_{i:03d}.json"
        if (
            d["owners"] != owners
            or d["input"] != g["input"]
            or g["input"] != inputs[1][1][key]
            or cached != add["owners"]["partners"]
            or set(d["outputs"]) != {m for m in study.ARMS[1:] if owners[m] == m}
        ):
            raise ValueError("Cache assignment drift")
        values = {"coupled": {**old["scores"], **add["scores"]}[cached]}
        proof = {"coupled": cached}
        for m in study.ARMS[1:]:
            if owners[m] == "rejected":
                cause = items[m]["failure"]
                if not g["scores"][m][cause]:
                    raise ValueError("Rejected plan drift")
                r = {"drawing": {"status": cause}, "rejection": cause}
            elif owners[m] != m:
                values[m] = values[owners[m]]
                proof[m] = {"owner": owners[m]}
                continue
            else:
                r = d["outputs"][m]
                if ("rules" in r and r["rules"] != codes[m]) or (
                    r["drawing"]["status"] == "ok"
                    and study.draw.structure(r["drawing"]["geometry"])
                    != study.draw.shape(items[m]["actions"])
                ):
                    raise ValueError("Drawing drift")
            values[m], proof[m] = grade.evaluate(
                r, truth[i - 1], g["scores"][m]["exact"]
            )
        for m in study.ARMS:
            study.previous.check(values[m], g["scores"][m]["exact"])
        yield {
            "rank": i,
            "input": sources[0][1][key],
            "grade": sources[1][1][key],
            "scores": values,
            "proof": proof,
            "discrete": g["scores"],
            **{k: g[k] for k in ("unseen", "novel", "group")},
        }


def tables(data):
    totals = {}
    pairs = []
    effects = []
    for tag, n in SUPPORT.items():
        rows = [r for r in data if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        vals = {}
        for m in study.ARMS:
            for proj in grade.CONTROLS:
                v = [r["scores"][m][proj] for r in rows]
                z = {k: sum(x[k] for x in v) for k in grade.FIELDS}
                z["peak_um"] = max(x["peak_um"] for x in v)
                for k in ("iou_ppm", "f1_ppm"):
                    z[k] = round(z[k] / n)
                totals[tag, m, proj] = {
                    "support": tag,
                    "layout": m,
                    "method": proj,
                    "n": n,
                    **z,
                }
                vals[m, proj] = np.array([[x[k] for k in grade.METRICS] for x in v])
        for layout, method in (
            ("unconditional", "program"),
            ("coupled", "program"),
            ("local", "raw"),
            ("local", "equal"),
            ("local", "mode"),
        ):
            delta = vals["local", "program"] - vals[layout, method]
            scales = np.array(
                [1000000 if k.endswith("_ppm") else 1 for k in grade.METRICS]
            )
            intervals = cluster([r["group"] for r in rows], delta / scales)
            for k, col, ci in zip(grade.METRICS, delta.T, intervals, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "layout": "local",
                        "method": "program",
                        "other_layout": layout,
                        "baseline": method,
                        "metric": k,
                        "rise": int((col > 0).sum()),
                        "fall": int((col < 0).sum()),
                        **{
                            q: ci[q]
                            for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    for metric in ("oriented", "exact", "full"):
        for a in (0, 1):
            for b in (0, 1):
                sub = [
                    r["scores"]
                    for r in data
                    if r["discrete"]["local"][metric] == a
                    and r["discrete"]["unconditional"][metric] == b
                ]
                for k in ("complete", "t2", "verified", "joint"):
                    diff = [
                        z["local"]["program"][k] - z["unconditional"]["program"][k]
                        for z in sub
                    ]
                    effects.append(
                        {
                            "structure": metric,
                            "local": a,
                            "unconditional": b,
                            "n": len(sub),
                            "metric": k,
                            "gain": diff.count(1),
                            "loss": diff.count(-1),
                        }
                    )
    return {
        "contact_drawings.csv": list(totals.values()),
        "contact_drawing_pairs.csv": pairs,
        "contact_drawing_effects.csv": effects,
    }


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": study.stamp(paired),
        "draw": DRAW,
        "labels": LABELS,
        "refs": digest(refs),
        "old": study.previous.ORIGINAL,
        "added": study.previous.ADDED,
        "grader": digest(Path(grade.__file__)),
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / study.STUDY / "geometry"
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
