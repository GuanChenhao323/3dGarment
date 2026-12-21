"""Assess paired residual scenarios on fixed S29 drawings with sealed predictions."""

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
from free_boundary_lengths import restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output

from experiments.structure import check_visual_seam_votes as check
from experiments.structure import grade_role_votes as parent
from experiments.structure import residual_gathers as model
from sewable.gen.stitch_program import compact

g = check.g
base = g.base
s = g.sp
STUDY = model.STUDY + "/grade"
DRAW = "c4928b895fdb13c54b1e85b0a7b8c2d97a8a410d0d99b90a0803a3d9b62c062a"
METHODS = ("program", *model.METHODS)
METRICS = (
    "full_rule",
    "full",
    "gather_hits",
    "hits",
    "on_program",
    "on_mode",
    "eligible",
)
PAIRS = [("joint", b) for b in METHODS if b != "joint"]


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "parent": g.protocol(features, paired, refs),
        "grade": check.FULL,
        "metrics": digest(Path(parent.__file__)),
        "model": model.protocol(features, paired),
        "predictions": DRAW,
    }


def rows(features, root, paired, refs, ids):
    src = s.sources(features, root, paired)
    archives = []
    for folder, h, stamp in (
        (model.STUDY, DRAW, model.protocol(features, paired)),
        (g.STUDY, check.FULL, g.protocol(features, paired, refs)),
        (s.STUDY, g.DRAW, s.protocol(features, paired)),
    ):
        v = s.verify(root / folder, h)
        if read(v[0] / "protocol.json") != stamp:
            raise ValueError("Input drift")
        archives.append(v)
    truth = cohort(paired, refs)
    for i in ids:
        new, old, solved = [checked(*v, i) for v in archives]
        key = f"case_{i:03d}.json"
        head, entry, codes, files, plan = s.case(src, i)
        if (
            new["input"] != src[-1][1][key]
            or old["input"] != archives[2][1][key]
            or solved["input"] != files
            or head != old["head"]
        ):
            raise ValueError("Unpaired plans")
        ref = truth[i - 1]
        obj = entry["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        positions = {tuple(v) for seam in obj["stitches"] for v in seam[:2]}
        sol = s.resolve(entry, codes, solved)
        lengths = {
            m: g.previous.prior.ed.lengths(restore(p, **sol[m]["step"]), positions)
            for m in ("mode", "program")
        }
        origin = old["scores"]
        links = old["proof"]["initial"]["correspondence"]
        target = g.old.expected(*g.old.reference(ref))
        gold = annotated(
            g.old.structure(json.loads(ref["geometry_text"])), truth=target
        )
        ordered, complete = rings(gold, True), rings(gold, False)
        pred = named(plan["partners"])
        programs = {
            "program": codes["program"],
            **new["codes"],
        }
        if set(programs) != set(METHODS):
            raise ValueError("Missing reader")
        scores = {}
        cache = {}
        for m, a in programs.items():
            t = compact(a)
            if t not in cache:
                cache[t] = parent.score(
                    obj, a, target, links, pred, ordered, complete, lengths, origin
                )
            z = cache[t].copy()
            z["changes"] = sum(u != v for u, v in zip(a, codes["program"], strict=True))
            z["changed"] = int(z["changes"] > 0)
            # Shift and Frequency denote different readers in S42 and S52.
            if m == "program":
                if a != entry["rules"]["program"]:
                    raise ValueError("Program commands changed")
                if (
                    any(z[k] != origin[m][k] for k in z.keys() & origin[m].keys())
                    or z["on_mode"] != origin[m]["attached"]
                ):
                    raise ValueError("Original scoring drift")
                if z["on_program"] != origin[m]["joint"]:
                    raise ValueError("Changed execution")
            if m != "program" and any(
                z[k] != scores["program"][k]
                for k in (
                    "kind",
                    "direction",
                    "gather_type",
                    "gather_side",
                    "full_side",
                )
            ):
                raise ValueError("Role changed")
            prior = scores.get("program", z)
            z["eligible"] = int(z["full_rule"] and not prior["self_program"])
            z["new_eligible"] = int(z["eligible"] and not prior["full_rule"])
            z["lost_eligible"] = int(
                not z["full_rule"] and not prior["self_program"] and prior["full_rule"]
            )
            z["different"] = int(a != new["codes"]["marginal"])
            z["active"] = int(new["support"] >= 16)
            z["with_gathers"] = int(new["pairs"] > 0)
            scores[m] = z
        yield {
            "rank": i,
            "input": [v[1][key] for v in archives],
            "scores": scores,
            **{k: old[k] for k in ("group", "novel", "unseen")},
        }


def decision(summary):
    rows = {r["method"]: r for r in summary if r["support"] == "all"}
    v, b = rows["joint"], rows["program"]
    return {
        "pass_reader": int(
            v["full_rule"] >= b["full_rule"] + 5
            and all(
                v["full_rule"] > rows[k]["full_rule"]
                for k in ("marginal", "shift", "frequency")
            )
        ),
        "test_drawing": int(max(v["eligible"], b["eligible"]) >= 5),
    }


def tables(result):
    scores = []
    pairs = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Different denominator")
        for m in METHODS:
            v = [r["scores"][m] for r in rows]
            scores.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(x[k] for x in v) for k in v[0]},
                }
            )
        for m, b in PAIRS:
            delta = np.array(
                [[r["scores"][m][k] - r["scores"][b][k] for k in METRICS] for r in rows]
            )
            ci = cluster([r["group"] for r in rows], delta)
            for key, x, stats in zip(METRICS, delta.T, ci, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "control": b,
                        "metric": key,
                        "net": int(x.sum()),
                        "rise": int(sum(x > 0)),
                        "fall": int(sum(x < 0)),
                        **{
                            k: stats[k]
                            for k in (
                                "groups",
                                "positive",
                                "negative",
                                "lo_ppm",
                                "hi_ppm",
                                "delta_ppm",
                            )
                        },
                    }
                )
    return {
        "residual_gathers.csv": scores,
        "residual_gather_pairs.csv": pairs,
        "residual_gather_gate.csv": [decision(scores)],
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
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
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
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
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
