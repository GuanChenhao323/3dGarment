"""Measure cyclic contact scoring at actual and reference-only panel budgets."""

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

from experiments.structure import ring_credit as src
from experiments.structure import slot_ceiling as ceiling
from sewable.gen.stitch_program import compact

base = src.base
cap = ceiling.cap
prev = ceiling.prev
STUDY = src.STUDY + "_grade"
PRED = "34160bbe1916d12d5c3042d95a220bd58ddea291cb47de0a43b6257027110036"
PRIOR = "9862f4e5dfd677592d860a5434bcda812c305a4f69a97331d2ce634457b8f2b2"
LARGE = (*src.ARMS, "before")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": src.protocol(features, paired),
        "prior": ceiling.protocol(features, paired, refs),
        "receipts": [PRED, PRIOR, ceiling.parent.PRIOR],
    }


def validate(a, m, vocab):
    ids = a["extra"][m]
    keys = {(vocab[j][0], src.beam.cycle(vocab[j][1])) for j in ids}
    required = a["anchor"] if m == "before" else a["proposals"][m]["initial"]
    if (
        len(keys) != len(ids)
        or len(ids) != len(a["extra"]["old"])
        or not set(required).issubset(ids)
        or max(Counter(p for p, _ in keys).values()) > 4
    ):
        raise ValueError("Invalid ranking bank")
    return [vocab[j] for j in ids]


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    prior = ar(root, src.source.STUDY, src.source.protocol(features, paired), src.PRED)
    grade = ar(
        root, prev.STUDY, prev.protocol(features, paired, refs), ceiling.parent.PRIOR
    )
    check = ar(root, ceiling.STUDY, ceiling.protocol(features, paired, refs), PRIOR)
    raw, bank = src.model.train(paired, 10000)
    vocab = sorted({(p, src.model.untyped(v)) for p, v in raw})
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, prior, grade, check
        a, b, c, d = [checked(*v, i) for v in archives]
        if (
            a["input"] != prior[1][f]
            or d["input"][:2] != [prior[1][f], grade[1][f]]
            or any(a[k] != b[k] for k in ("budget", "anchor"))
            or a["proposals"]["old"] != b["proposals"]["old"]
            or a["extra"]["old"] != b["extra"]["four"]
        ):
            raise ValueError("Control drift")
        opts = {int(j): (p, tuple(map(tuple, v))) for j, (p, v) in a["panels"].items()}
        if any(vocab[j] != v for j, v in opts.items()):
            raise ValueError("Vocabulary drift")
        r = truth[i - 1]
        obj = cap.old.structure(json.loads(r["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(r)))
        cat = prev.prev.verify.Refined()
        t = cat.index(obj)
        scores = {}
        proofs = {}
        extra = {}
        for m in LARGE:
            choices = validate(a, m, vocab)
            z = cap.certify(gold, bank, cap.index(choices, False), False, 1)
            if z["plan"] and cat.index(cap.grade.layout(z["plan"])) != t:
                raise ValueError("Invalid witness")
            extra[m] = z
            if m == "before":
                continue
            scores[m], proofs[m] = prev.evaluate(a, m, opts, bank, gold, cat, t)
            if scores[m]["support"] and not z["supported"]:
                raise ValueError("Non-nested support")
        if (
            scores["old"] != c["scores"]["balanced"]
            or proofs["old"] != c["proofs"]["balanced"]
            or any(d["scores"]["four"][k] != v for k, v in extra["old"].items())
        ):
            raise ValueError("Prior proof drift")
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "proofs": proofs,
            "extra": extra,
            **{k: c[k] for k in ("group", "novel", "unseen")},
        }


def gate(a, b):
    p = a["pair"]
    return int(
        all(p[k] >= a["old"][k] + 5 for k in ("first_exact", "first_amount"))
        and p["first_amount"] > max(a[m]["first_amount"] for m in ("single", "plain"))
        and b["pair"]["support"] >= 10
        and not any(v["unknown"] for v in a.values())
    )


def compare(part, tag):
    bank = {m: np.array([r["extra"][m]["supported"] for r in part]) for m in LARGE}
    out = []
    for m, x in bank.items():
        y = bank["old"]
        low = (x == 1).astype(int) - (y != 0).astype(int)
        high = (x != 0).astype(int) - (y == 1).astype(int)
        ci = cluster([r["group"] for r in part], np.stack((low, high), axis=1))
        out.append(
            {
                "subset": tag,
                "method": m,
                "n": len(part),
                "supported": int(sum(x == 1)),
                "unknown": int(sum(x < 0)),
                "gain": int(sum(low > 0)),
                "loss": int(sum(high < 0)),
                "lo_ppm": ci[0]["lo_ppm"],
                "hi_ppm": ci[1]["hi_ppm"],
            }
        )
    return out


def tables(result):
    out = []
    pairs = []
    upper = []
    cells = {}
    for tag, n in prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Denominator drift")
        cells[tag] = {}
        for arm in src.ARMS:
            v = [r["scores"][arm] for r in part]
            z = {
                "subset": tag,
                "method": arm,
                "n": n,
                **{k: sum(t[k] for t in v) for k in v[0]},
            }
            out.append(z)
            cells[tag][arm] = z
        pairs.extend(prev.paired_rows(part, tag, src.ARMS))
        upper.extend(compare(part, tag))
    return {
        "ring_credit.csv": out,
        "ring_credit_pairs.csv": pairs,
        "ring_credit_upper.csv": upper,
        "ring_credit_gate.csv": [{"advance": gate(cells["all"], cells["novel"])}],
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
