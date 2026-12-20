"""Compare prior and cardinality-based decodes after the blind run is sealed."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from stitch_topology import structure

from experiments.structure import evaluate_atomic as prev
from experiments.structure import evaluate_recurring as historic
from experiments.structure import evaluate_walk as base
from experiments.structure import execute_join_counts as draw
from sewable.gen.stitch_program import compact

OLDGRADE = "e708f53981a4753b1f42f89888a94af3e093fd5481c2a82a07bd61644543de67"
ALL = draw.BASES + draw.NEW
LEVELS = prev.LEVELS
RAW = ("frequency", "predicted", "shift")


def counts(graph):
    return Counter(tuple(sorted((p, q))) for (p, _), (q, _), _ in graph[1])


def diagnostics(target, row, c, prior):
    gold = counts(target)
    index = {k: i for i, k in enumerate(c.keys)}
    multi = {
        k: n for k, n in gold.items() if k in index and len(c.counts[index[k]]) > 1
    }
    feasible = {k: n for k, n in gold.items() if k in index and n in c.counts[index[k]]}
    raw = {m: {k: row["modes"][m][index[k]] for k in multi} for m in RAW}
    contact = {k for k, x in zip(c.keys, row["contact"], strict=True) if x}
    detail = {}
    predictions = {}
    for m in ALL:
        p = row["plans"][m]
        pred = named(p) if "actions" in p else ({}, [])
        got = counts(pred)
        predictions[m] = got
        if m in draw.NEW and any(
            k not in index or n not in c.counts[index[k]] for k, n in got.items()
        ):
            raise ValueError("Unsupported choice")
        same = set(pred[0]) == set(target[0])
        detail[m] = {
            "roster": int(same),
            "miss": len(gold.keys() - got.keys()),
            "extra": len(got.keys() - gold.keys()),
            "shared": len(gold.keys() & got.keys()),
            "wrong": sum(gold[k] != got[k] for k in gold.keys() & got.keys()),
            "contact_match": int(gold.keys() == got.keys()),
            "pair_match": int(gold == got),
            "named_graph": int(same and gold == got),
            "multi_hit": sum(got[k] == n for k, n in multi.items()),
            "multi_absent": sum(got[k] == 0 for k in multi),
            "rejected": int("actions" not in p),
        }
    info = {
        "pairs": len(gold),
        "unknown_pair": len(gold.keys() - index.keys()),
        "unsupported": len(gold) - len(feasible),
        "multi": len(multi),
        "multi_unsupported": len(multi.keys() - feasible.keys()),
        "contact_miss": len(gold.keys() - contact),
        "contact_extra": len(contact - gold.keys()),
        "contact_match": int(contact == gold.keys()),
    }
    for m in RAW:
        local = {k for k, n in multi.items() if raw[m][k] == n}
        final = {k for k, n in multi.items() if predictions[m][k] == n}
        info.update(
            {
                m + "_correct": len(local),
                m + "_kept": len(local & final),
                m + "_repaired": len(final - local),
                m + "_dropped": sum(predictions[m][k] == 0 for k in local),
            }
        )
    # Did an image-specific correction to the modal count survive decoding?
    for m in ("frequency", "shift"):
        for direction, b, d in (("gain", "predicted", m), ("loss", m, "predicted")):
            keys = {k for k, n in multi.items() if raw[b][k] == n != raw[d][k]}
            prefix = m + "_" + direction
            info.update(
                {
                    prefix: len(keys),
                    prefix + "_survive": sum(
                        predictions[b][k] == gold[k] for k in keys
                    ),
                    prefix + "_unique": sum(
                        predictions[b][k] == gold[k] != predictions[d][k] for k in keys
                    ),
                    prefix + "_absent": sum(predictions[b][k] == 0 for k in keys),
                }
            )
    lost = bool(
        prior["scores"]["bundles"]["incidence"]
        and not prior["scores"]["free"]["incidence"]
        and prior["detail"]["bundles"]["same_names"]
        and prior["detail"]["free"]["names_wrong_count"]
    )
    return {"detail": detail, "local": info, "lost": lost}


def grade(root, paired, refs, pred, ids):
    c, _ = draw.menu(root)
    files = read(pred / "all/done.json")["files"]
    old = root / prev.STUDY / "grade"
    if digest(old / "all/done.json") != OLDGRADE:
        raise ValueError("Changed prior grades")
    grades = read(old / "all/done.json")["files"]
    truth = cohort(paired, refs)
    for r in historic.grade(root, paired, refs, pred, ids):
        i = r["rank"]
        row = checked(pred, files, i)
        prior = checked(old, grades, i)
        if any(r["scores"][m] != prior["scores"][m] for m in draw.BASES):
            raise ValueError("Prior grade mismatch")
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        extra = diagnostics(target, row, c, prior)
        for m in ALL:
            if extra["detail"][m]["named_graph"] > r["scores"][m]["incidence"]:
                raise ValueError("Inconsistent graph match")
        yield {**r, **extra}


def decision(summary):
    a = summary["all", "predicted"]
    n = summary["novel", "predicted"]
    benefit = (
        all(
            a["incidence"] >= summary["all", m]["incidence"] + 5
            for m in ("frequency", "support", "shift")
        )
        and n["incidence"] >= summary["novel", "frequency"]["incidence"] + 2
        and a["full"] >= summary["all", "frequency"]["full"]
    )
    return {
        "benefit": int(benefit),
        "promote": int(
            benefit
            and n["incidence"] >= 8
            and n["oriented"] >= 6
            and a["incidence"] >= 302
            and a["full"] >= 107
        ),
    }


def totals(records):
    return {k: sum(r[k] for r in records) for k in sorted(records[0])}


def tables(rows):
    counts = []
    pairs = []
    detail = []
    local = []
    recovery = []
    summary = {}
    lost = [r for r in rows if r["lost"]]
    if len(lost) != 89:
        raise ValueError("Different error cohort")
    for m in ALL:
        recovery.append(
            {
                "method": m,
                "n": len(lost),
                **totals([r["scores"][m] for r in lost]),
                **totals([r["detail"][m] for r in lost]),
            }
        )
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing examples")
        local.append({"support": tag, "n": n, **totals([r["local"] for r in sub])})
        values = {}
        for m in ALL:
            records = [r["scores"][m] for r in sub]
            rec = {"support": tag, "method": m, "n": n, **totals(records)}
            counts.append(rec)
            detail.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **totals([r["detail"][m] for r in sub]),
                }
            )
            summary[tag, m] = rec
            values[m] = np.array([[v[k] for k in LEVELS] for v in records])
        for left, right in (("predicted", m) for m in ALL if m != "predicted"):
            diff = values[left] - values[right]
            for k, col, ci in zip(
                LEVELS, diff.T, cluster([r["group"] for r in sub], diff), strict=True
            ):
                pairs.append(
                    {
                        "support": tag,
                        "method": left,
                        "baseline": right,
                        "metric": k,
                        "gain": int((col > 0).sum()),
                        "loss": int((col < 0).sum()),
                        **{
                            t: ci[t]
                            for t in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )

    return {
        "join_counts.csv": counts,
        "join_pairs.csv": pairs,
        "join_detail.csv": detail,
        "join_local.csv": local,
        "join_recovery.csv": recovery,
        "join_gate.csv": [decision(summary)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if first and published:
        raise ValueError("Invalid replay")
    stage = "grade"
    out = root / draw.STUDY / stage
    out.mkdir(exist_ok=True, parents=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    pred = root / draw.STUDY / "execute"
    base.check(pred, "all")
    if (
        read(pred / "protocol.json") != draw.protocol(paired)
        or len(read(pred / "all/done.json")["files"]) != 500
    ):
        raise ValueError("Unsealed outputs")
    stamp = {
        "code": digest(Path(__file__)),
        "grader": digest(Path(historic.__file__)),
        "comparison": OLDGRADE,
        "pred": digest(pred / "all/done.json"),
        "references": digest(refs),
        "paired": digest(paired / "paired.json"),
    }
    stream = grade(root, paired, refs, pred, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    saved = {}
    rows = []
    for i, r in zip(ids, stream, strict=True):
        if i != r["rank"]:
            raise ValueError("Missing rank")
        if i % 100 == 0:
            print(stage, i, flush=True)
        obj = json.loads(compact({**r, "source": source}))
        p = out / f"case_{i:03d}.json"
        if published or not first and i in PILOT:
            if read(p) != obj:
                raise ValueError("Drift at rank " + str(i))
        else:
            record_json(p, obj)
        saved[p.name] = digest(p)
        rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            f.read_bytes() != render(v)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Stale report")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
