"""Separate role and contact-order conflicts in the same predicted local panels."""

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

from experiments.structure import grade_port_profiles as prev
from sewable.gen.stitch_program import compact

base = prev.base
study = prev.gen
test = prev.test
g = prev.g
STUDY = study.STUDY + "_agreement"
SPEC = Path("docs/port-agreement.md")
RECEIPT = "e4efc19eb6165fef9fbad00d2304dc7e829de7e3f8bcccb6577f78581fb3427f"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": prev.protocol(features, paired, refs),
        "grades": RECEIPT,
    }


def compare(v, w, prior, typed):
    if (
        v["full"] != prior["mix"]
        or v["profile_bound"] != prior["profiles"]
        or v["original"] != prior["graph"]
    ):
        raise ValueError("S71 mismatch")
    if any(r["full_truncated"] or r["relaxed_truncated"] for r in (v, w)):
        raise ValueError("Incomplete comparison")
    a, b, c, d = v["full"], w["full"], w["relaxed"], w["profile_bound"]
    if (
        not a <= b <= c <= d
        or (not typed and a != b)
        or v["relaxed"] != c
        or v["profile_bound"] != d
    ):
        raise ValueError("Non-nested support")
    return {
        "direct": prior["graph"],
        "full": a,
        "unsigned": b,
        "counts": c,
        "profiles": d,
        "role": b - a,
        "order": c - b,
        "partner": d - c,
        "missing": 1 - d,
    }


def rows(features, root, paired, refs, ids):
    src = g.sp.verify(root / study.cert.STUDY, study.SOURCE)
    pred = g.sp.verify(root / study.STUDY, prev.PRED)
    grade = g.sp.verify(root / prev.STUDY, RECEIPT)
    if read(grade[0] / "protocol.json") != prev.protocol(features, paired, refs):
        raise ValueError("Protocol drift")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        a, b, c = [checked(*v, i) for v in (src, pred, grade)]
        if c["input"][:2] != [src[1][key], pred[1][key]]:
            raise ValueError("List drift")
        target = test.reference(
            prev.prior.selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        scores = {}
        for m in study.model.ARMS:
            scores[m] = {}
            for k in prev.ARMS:
                plans = (
                    [p["plan"] for p in a["menus"][m]["plans"]]
                    if k == "original"
                    else b["menus"][m][k]["plans"]
                )
                z = c["scores"][m][k]
                plain = test.evaluate(
                    [test.messages(p, False) for p in plans], target, z["graph"]
                )
                typed = (
                    test.evaluate(
                        [test.messages(p, True) for p in plans], target, z["graph"]
                    )
                    if m == "typed"
                    else plain
                )
                scores[m][k] = compare(typed, plain, z, m == "typed")
        yield {
            "rank": i,
            "input": grade[1][key],
            "scores": scores,
            "novel": c["novel"],
            "unseen": c["unseen"],
        }


def tables(result):
    out = []
    for tag, n in g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Denominator drift")
        for m in study.model.ARMS:
            for k in prev.ARMS:
                v = [r["scores"][m][k] for r in part]
                out.append(
                    {
                        "support": tag,
                        "method": m,
                        "policy": k,
                        "n": n,
                        **{j: sum(t[j] for t in v) for j in v[0]},
                    }
                )
    return {"port_agreement.csv": out}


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
