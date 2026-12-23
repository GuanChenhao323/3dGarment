"""Independently check sealed step contractions and carry forward unchanged controls."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_port_drift as prior
from experiments.structure import port_peak as selector
from sewable.gen.stitch_program import compact

grade = prior.grade
judge = grade.late.grade
g = grade.g
base = grade.base
STUDY = selector.STUDY + "_grade"
PRED = "4688f16ba8f756916b5bf4d034be401521662a65b77d22c744012f2fdea92756"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "pred": selector.protocol(features, paired),
        "parent": grade.protocol(features, paired, refs),
        "receipts": [prior.SOURCE, PRED],
    }


def rows(features, root, paired, refs, ids):
    src = selector.source.archives(features, root, paired)
    prev = g.sp.verify(root / grade.STUDY, prior.SOURCE)
    pred = g.sp.verify(root / selector.STUDY, PRED)
    if read(prev[0] / "protocol.json") != grade.protocol(
        features, paired, refs
    ) or read(pred[0] / "protocol.json") != selector.protocol(features, paired):
        raise ValueError("Changed protocol")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        a, b = [checked(*v, i) for v in (prev, pred)]
        if a["input"][0] != b["input"][-1] or a["input"][0] != src[-1][1][key]:
            raise ValueError("Wrong acceptance")
        v = a["scores"]["late"]
        scores = {
            k: v[k]
            for k in ("raw", "complete_program", "complete_equal", "always_program")
        }
        proof = {}
        steps = b["steps"]
        cache = {}
        for m in selector.METHODS:
            edited = {}
            for arm in ("program", "equal"):
                r = steps[arm][m]
                z = v["complete_" + arm]
                if bool(z["take"]) == (r["status"] == "declined"):
                    raise ValueError("Acceptance mismatch")
                if r["status"] == "replanned":
                    edited[arm] = {"status": "ok", "step": r["step"]}
                else:
                    scores[m + "_" + arm] = z
            if not edited:
                continue
            signature = compact(edited)
            if signature in cache:
                owner = cache[signature]
                proof[m] = {"owner": owner}
                for arm in edited:
                    scores[m + "_" + arm] = scores[owner + "_" + arm]
                continue
            cache[signature] = m
            chain, obj, codes, sol, _ = selector.inputs(src, i)
            if chain != b["input"]:
                raise ValueError("Input drift")
            ref = truth[i - 1]
            pair = judge.old.reference(ref)
            z, proof[m] = judge.grade(
                obj, codes, {**sol, **edited}, ref, pair, judge.old.expected(*pair)
            )
            if grade.one(z, "equal", False) != v["raw"]:
                raise ValueError("Raw drift")
            for arm in edited:
                if not z[arm + "_valid"] or not z[arm + "_self_pass"]:
                    raise ValueError("Invalid replanned solution")
                scores[m + "_" + arm] = grade.one(z, arm, True)
        yield {
            "rank": i,
            "input": [prev[1][key], pred[1][key]],
            "proof": proof,
            "scores": {"late": scores},
            "stats": {
                arm + "_" + m: {
                    "replanned": int(r["status"] == "replanned"),
                    "peak_change_um": r.get("after_um", 0) - r.get("before_um", 0),
                    "larger": int(r.get("after_um", 0) > r.get("before_um", 0)),
                    "fallback": int(r["status"].startswith("fallback")),
                }
                for arm, d in steps.items()
                for m, r in d.items()
            },
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def gate(main):
    checks = []
    for m in selector.METHODS:
        x = main[m + "_program"]
        z = grade.decision(main["raw"], main["always_program"], x)
        verified = int(x["verified"] >= 76)
        checks.append(
            {**z, "verified_retained": verified, "passed": z["passed"] * verified}
        )
    u, v = [main[m + "_program"] for m in selector.METHODS]
    reserve = checks[1]["passed"] and (
        not checks[0]["passed"]
        or (v["joint"], v["verified"]) >= (u["joint"], u["verified"])
    )
    checks[0]["chosen"] = int(checks[0]["passed"] and not reserve)
    checks[1]["chosen"] = int(reserve)
    return checks


def tables(result):
    scores = []
    pairs = []
    stats = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        for k in sorted(rows[0]["scores"]["late"]):
            v = [r["scores"]["late"][k] for r in rows]
            scores.append(
                {
                    "support": tag,
                    "n": n,
                    "policy": k,
                    **{j: sum(t[j] for t in v) for j in v[0]},
                }
            )
        for k in sorted(rows[0]["stats"]):
            v = [r["stats"][k] for r in rows]
            stats.append(
                {
                    "support": tag,
                    "n": n,
                    "arm": k,
                    **{j: sum(t[j] for t in v) for j in v[0]},
                }
            )
        for m in selector.METHODS:
            for control in ["raw", m + "_equal", "complete_program"] + (
                ["uniform_program"] if m == "reserve" else []
            ):
                pairs.extend(
                    {"support": tag, **z}
                    for z in grade.paired(rows, "late", m + "_program", control)
                )
    main = {v["policy"]: v for v in scores if v["support"] == "all"}
    return {
        "port_peak.csv": scores,
        "port_peak_steps.csv": stats,
        "port_peak_pairs.csv": pairs,
        "port_peak_gate.csv": gate(main),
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
