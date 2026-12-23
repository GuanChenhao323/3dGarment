"""Measure the support cost of a global budget and of local cyclic rankings."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_cyclic_evidence as parent
from sewable.gen.stitch_program import compact

base = parent.base
cap = parent.cap
src = parent.src
beam = src.beam
prev = parent.prev
STUDY = beam.model.STUDY + "/slot_ceiling"
CAPACITY = "819f092e5a8a9c889b42d4b7dca26b6a37b19ba6ada102c3dcce7393f306938c"
ORDER = ("budget", "four", "sixteen", "full")
ARMS = (*ORDER, "shift")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(src.EXTRA),
        "prior": parent.protocol(features, paired, refs),
        "capacity": cap.protocol(features, paired, refs),
        "source": CAPACITY,
    }


def obstacle(scores):
    vals = [scores[k]["supported"] for k in ORDER]
    resolved = [v for v in vals if v >= 0]
    if resolved != sorted(resolved) or (
        scores["shift"]["supported"] == 1 and vals[-1] == 0
    ):
        raise ValueError("Non-monotone support")
    if -1 in vals:
        return "unresolved"
    return next((k for k, v in zip(ORDER, vals, strict=True) if v), "absent")


def validate(row, vocab):
    groups = row["extra"]
    anchor = set(row["anchor"])
    old = row["proposals"]["old"]
    if not (
        set(old["kept"])
        <= set(old["initial"])
        <= set(groups["four"])
        <= set(groups["sixteen"])
    ):
        raise ValueError("Nested list changed")
    for k, limit in (("four", 4), ("shift", 4), ("sixteen", 16)):
        ids = groups[k]
        keys = {(vocab[j][0], beam.cycle(vocab[j][1])) for j in ids}
        if (
            len(keys) != len(ids)
            or not anchor.issubset(ids)
            or min(ids) < 0
            or max(Counter(p for p, _ in keys).values()) > limit
        ):
            raise ValueError("Invalid list")
    return {"budget": old["kept"], **groups}


def rows(features, root, paired, refs, ids):
    ar = beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), parent.PRED)
    old = ar(root, prev.STUDY, prev.protocol(features, paired, refs), parent.PRIOR)
    prior = ar(root, cap.STUDY, cap.protocol(features, paired, refs), CAPACITY)
    raw, bank = beam.model.train(paired, 10000)
    vocab = sorted({(p, beam.model.untyped(v)) for p, v in raw})
    full = cap.index(vocab, False)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = (pred, old, prior)
        a, b, c = [checked(*v, i) for v in archives]
        if a["input"] != b["input"][0] or any(
            c[k] != b[k] for k in ("novel", "unseen")
        ):
            raise ValueError("Wrong source or split")
        banks = validate(a, vocab)
        ref = truth[i - 1]
        obj = cap.old.structure(json.loads(ref["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(ref)))
        cat = prev.prev.verify.Refined()
        t = cat.index(obj)
        scores = {}
        for k in ARMS:
            lookup = (
                full if k == "full" else cap.index([vocab[j] for j in banks[k]], False)
            )
            z = cap.certify(gold, bank, lookup, False, 1)
            if z["plan"] and cat.index(cap.grade.layout(z["plan"])) != t:
                raise ValueError("Invalid witness")
            if (k == "budget" and z != b["proofs"]["balanced"]["witness"]) or (
                k == "full" and z != {key: c["scores"]["plain_shape"][key] for key in z}
            ):
                raise ValueError("S59 or S79 drift")
            scores[k] = {**z, "size": len(vocab) if k == "full" else len(banks[k])}
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "first": obstacle(scores),
            **{k: b[k] for k in ("group", "novel", "unseen")},
        }


def tables(result):
    out = []
    paired = []
    losses = []
    for tag, n in prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Denominator drift")
        cells = {}
        for k in ARMS:
            v = [r["scores"][k] for r in part]
            cells[k] = np.array([z["supported"] for z in v])
            out.append(
                {
                    "subset": tag,
                    "method": k,
                    "n": n,
                    "states": sum(z["size"] for z in v),
                    "local": sum(z["local"] for z in v),
                    "yes": int(sum(cells[k] == 1)),
                    "unknown": int(sum(cells[k] < 0)),
                    "max_nodes": max(z["nodes"] for z in v),
                }
            )
        losses.append(
            {
                "subset": tag,
                "n": n,
                **{
                    k: sum(r["first"] == k for r in part)
                    for k in (*ORDER, "absent", "unresolved")
                },
            }
        )
        for x, y in (
            ("four", "shift"),
            ("four", "budget"),
            ("sixteen", "four"),
            ("full", "sixteen"),
        ):
            a, b = cells[x], cells[y]
            low = (a == 1).astype(int) - (b != 0).astype(int)
            high = (a != 0).astype(int) - (b == 1).astype(int)
            ci = cluster([r["group"] for r in part], np.stack((low, high), axis=1))
            paired.append(
                {
                    "subset": tag,
                    "method": x,
                    "control": y,
                    "n": n,
                    "gain": int(sum(low > 0)),
                    "loss": int(sum(high < 0)),
                    "unknown": int(sum(low != high)),
                    "min_delta": int(low.sum()),
                    "max_delta": int(high.sum()),
                    "groups": ci[0]["groups"],
                    "lo_ppm": ci[0]["lo_ppm"],
                    "hi_ppm": ci[1]["hi_ppm"],
                }
            )
    return {
        "slot_ceiling.csv": out,
        "slot_ceiling_pairs.csv": paired,
        "slot_ceiling_losses.csv": losses,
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
