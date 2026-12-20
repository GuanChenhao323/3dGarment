"""Guarded two-start projection on frozen autonomous drawings with sealed selection."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_addresses import assess
from grade_typed_links import SUPPORT
from guard_cut_geometry import failures
from paired8_transfer import load_sources, reconstruct, reference
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW, solve
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_agreed_values import get
from project_stitch_addresses import ARMS, answers
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import impossible
from verify_rooted_reader import FIELDS, measure, select

from experiments.structure import evaluate_walk as base
from experiments.structure import shared_motion as sh
from sewable.gen.stitch_program import compact

SPEC = Path("docs/guarded-autonomous.md")
GROUPS = "dd07cad05d8dc944c61b10641bb46eb1c6140d5fe96510d57500691567531e8e"
QUALITY = ("iou_ppm", "f1_ppm")
METRICS = (*FIELDS, "own")
METHODS = {
    "program": ("emitted", "procedure", "equal"),
    "geometry": ("procedure", "equal"),
}


def choose(p, sol, check=False):
    if sol["status"] != "ok":
        return {"state": sol["status"]}
    q, ops = reconstruct(p, {"x": sol}, "x")
    if check and compact(solve(p, ops)) != compact(sol):
        raise ValueError("Projection replay failed")
    if not ops:
        return {"state": "empty"}
    if sh.worst(q, ops) <= 3:
        return {"state": "satisfied"}
    blocked = sorted(impossible(p, ops))
    if blocked:
        return {"state": "excluded", "blocked": blocked}
    trials = {}
    best = None
    for name, seed in (("raw", None), ("old", q)):
        z, trace = sh.refine(p, ops, seed=seed)
        trials[name] = trace
        z = sh.replay(p, sh.serialize(p, z))
        trace["reached"] = int(sh.valid(p, z) and sh.worst(z, ops) <= 3)
        trace["accepted"] = int(trace["reached"] and not failures(z))
        if trace["accepted"]:
            motion = displacement(p, z)
            if best is None or motion < best["motion"]:
                winner = name
                best = {
                    "status": "ok",
                    "operations": ops,
                    "motion": motion,
                    "vertices": {k: v.vertices.tolist() for k, v in z.panels.items()},
                }
    if best is None:
        return {"state": "retained", "trials": trials}
    return {"state": "changed", "trials": trials, "start": winner, "solution": best}


def predict(text, arm, item, check):
    if "invalid" in item:
        return {m: {"state": "generation_rejected"} for m in METHODS[arm]}
    p, emitted, _ = parse_output(text, arm)
    if arm == "program" and compact(get(item, "emitted").get("operations")) != compact(
        emitted
    ):
        raise ValueError("Emitted operation drift")
    return {m: choose(p, get(item, m), check) for m in METHODS[arm]}


def execute(val, adr, ids):
    draw = adr / "inputs/generated"
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Wrong drawings")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    for i in ids:
        d = checked(draw, idx, i)
        if cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Design mismatch")
        yield {
            "rank": i,
            "input": idx[f"case_{i:03d}.json"],
            **{a: predict(texts[a][i - 1], a, d["drawings"][a], i <= 8) for a in ARMS},
        }


def audit(text, a, item, g, ref, pred, check):
    scores = {}
    proof = {}
    variants = {m: get(item, m) for m in item.get("variants", {})}
    for m, v in pred.items():
        old = g["results"][a + "_" + m]
        before = {**select(old), "own": old["own"]}
        after = before
        if v["state"] == "changed":
            new = v["solution"]
            if old["own"] or variants[m]["operations"] != new["operations"]:
                raise ValueError("Unexpected replacement")
            variants[m] = new
            after, proof[m] = measure(
                text, a, new, ref, g["proof"][a]["initial"], old["full_rule"]
            )
            if after["t1_fail"]:
                raise ValueError("Guard failed")
            after["own"] = 1
        elif bool(old["own"]) != (v["state"] == "satisfied"):
            raise ValueError("Self score drift")
        trials = v.get("trials", {})
        first = trials.get("raw", {}).get("first")
        scores[m] = {
            "before": before,
            "after": after,
            "state": v["state"],
            "first": int(bool(first and first["valid"] and first["peak"] <= 3)),
            "reached": int(any(t["reached"] for t in trials.values())),
            "errors": int(any("error" in t for t in trials.values())),
            "relation_rejected": old["relation_rejected"],
            "complete": old["complete"],
        }
    if check:
        other, _ = assess(
            text, a, {**item, "variants": variants} if variants else item, ref
        )
        if any(
            v["after"] != {**select(other[m]), "own": other[m]["own"]}
            for m, v in scores.items()
        ):
            raise ValueError("Independent grade drift")
    return {"scores": scores, "proof": proof, "checked": int(check)}


def grade(val, adr, refs, root, pred, ids):
    _, source, _, _, texts, truth = load_sources(val, adr, refs)
    prev = root / "slot_development/grade"
    base.check(prev, "all")
    if digest(prev / "all/done.json") != GROUPS:
        raise ValueError("Unexpected groups")
    groups = read(prev / "all/done.json")["files"]
    files = read(pred / "all/done.json")["files"]
    n = {a: 0 for a in ARMS}
    for i in ids:
        d, g, h = source(i)
        r = checked(pred, files, i)
        info = checked(prev, groups, i)
        if r["input"] != h["draw8"]:
            raise ValueError("Drawing drift")
        ref = reference(truth[i - 1])
        row = {
            "rank": i,
            "input": h,
            **{k: info[k] for k in ("group", "unseen", "novel")},
        }
        for a in ARMS:
            changed = any(v["state"] == "changed" for v in r[a].values())
            check = i <= 8 or (changed and n[a] < 3)
            n[a] += changed
            row[a] = audit(texts[a][i - 1], a, d["drawings"][a], g, ref, r[a], check)
        yield row


def promote(delta, n):
    return (
        delta["joint"] >= 3
        and min(delta["verified"], delta["t2"]) >= 0
        and max(delta["harm"], delta["t1_fail"]) <= 0
        and min(delta[k] for k in QUALITY) >= -1000 * n
    )


def tables(rows):
    totals = []
    effects = []
    flow = []
    gate = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing cohort")
        for a in ARMS:
            for m in METHODS[a]:
                v = [r[a]["scores"][m] for r in sub]
                key = {"support": tag, "arm": a, "method": m, "n": n}
                for stage in ("before", "after"):
                    t = {k: sum(z[stage][k] for z in v) for k in METRICS}
                    for k in QUALITY:
                        t[k] = round(t[k] / n)
                    totals.append({**key, "stage": stage, **t})
                flow.append(
                    {
                        **key,
                        **{
                            k: sum(z["state"] == k for z in v)
                            for k in (
                                "generation_rejected",
                                "relation_rejected",
                                "solver_failed",
                                "empty",
                                "satisfied",
                                "excluded",
                                "retained",
                                "changed",
                            )
                        },
                        **{
                            k: sum(z[k] for z in v)
                            for k in ("first", "reached", "errors")
                        },
                        **{
                            "changed_" + k: sum(
                                z["state"] == "changed" and z[k] for z in v
                            )
                            for k in ("complete",)
                        },
                        **{
                            "changed_" + k: sum(
                                z["state"] == "changed" and z["after"][k] for z in v
                            )
                            for k in ("full_rule", "verified", "joint", "t2")
                        },
                    }
                )
                diff = np.array(
                    [[z["after"][k] - z["before"][k] for k in METRICS] for z in v],
                    dtype=int,
                )
                if tag == "all" and m == "emitted":
                    gate.append(
                        {
                            "promote": int(
                                promote(dict(zip(METRICS, diff.sum(0), strict=True)), n)
                            )
                        }
                    )
                matrix = diff.astype(float)
                for k in QUALITY:
                    matrix[:, METRICS.index(k)] /= 1e6
                ci = cluster([r["group"] for r in sub], matrix)
                for k, col, b in zip(METRICS, diff.T, ci, strict=True):
                    effects.append(
                        {
                            **key,
                            "metric": k,
                            "higher": int(sum(col > 0)),
                            "lower": int(sum(col < 0)),
                            **{
                                j: b[j]
                                for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                            },
                        }
                    )
    return {
        "guardauto_counts.csv": totals,
        "guardauto_pairs.csv": effects,
        "guardauto_flow.csv": flow,
        "guardauto_gate.csv": gate,
    }


def run(val, adr, root, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "guarded_autonomous"
    out = study / stage
    out.mkdir(parents=True, exist_ok=True)
    ids = range(1, 9) if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": DRAW,
        "validation": DEVELOPMENT,
        "engine": [
            digest(Path("sewable", k))
            for k in ("gen/stitch_program.py", "eval/metrics.py", "eval/sewability.py")
        ],
        "implementation": [digest(Path(m.__file__)) for m in (base, sh)],
        "helpers": signature(
            (
                "shared_endpoint_bound",
                "shared_lengths",
                "guard_cut_geometry",
                "seam_reach",
                "repair_rectangular_panels",
                "fit_stitch_address_table",
                "cluster_plan_rules",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "project_stitch_addresses",
                "solve_rooted_reader",
                "verify_rooted_reader",
                "paired_program_peers",
                "solve_local_seam_graph",
                "grade_stitch_addresses",
                "rematch_coupled_images",
                "paired8_transfer",
                "project_agreed_values",
            )
        ),
    }
    if stage == "execute":
        stream = execute(val, adr, ids)
    else:
        pred = study / "execute"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Prediction seal")
        stamp.update(
            pred=digest(pred / "all/done.json"), refs=digest(refs), groups=GROUPS
        )
        stream = grade(val, adr, refs, root, pred, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream, strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 100 == 0:
            print(stage, j, flush=True)
        if published or not first and j in range(1, 9):
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        if stage == "grade":
            rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("val", "adr", "root"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("execute", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
