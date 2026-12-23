"""Check whether spending the released local budget yields usable boundaries."""

import argparse
import json
from pathlib import Path

import torch
from audit_ordered_instructions import annotated
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import beam_bundle as src
from sewable.gen.stitch_program import compact

prev = src.earlier
cap = prev.cap
base = src.base
STUDY = src.STUDY + "_grade"
PRED = "793809fa5a657ae1ca67338c28b96906375fb19a4f6208df951e10b0e89972d6"
PRIOR = "6158a10e1e0eafd86e3d2c5bf499101bf65bf9fadf2f6206fc9f4549fdffc069"
ARMS = ("balanced", *src.ARMS)


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": src.protocol(features, paired),
        "grade": prev.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR],
    }


def rows(features, root, paired, refs, ids):
    archive = src.beam.src.archive
    pred = archive(root, src.STUDY, src.protocol(features, paired), PRED)
    control = archive(
        root, src.beam.STUDY, src.beam.protocol(features, paired), prev.PRED
    )
    grades = archive(root, prev.STUDY, prev.protocol(features, paired, refs), PRIOR)
    raw, bank = src.model.train(paired, 10000)
    vocab = sorted({(p, src.model.untyped(v)) for p, v in raw})
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, control, grades
        a, b, c = [checked(*v, i) for v in archives]
        if (
            a["input"] != control[1][f]
            or c["input"][0] != a["input"]
            or any(a[k] != b[k] for k in ("budget", "anchor"))
        ):
            raise ValueError("Changed budget or input")
        opts = {
            int(j): (p, tuple(map(tuple, v)))
            for j, (p, v) in (b["panels"] | a["panels"]).items()
        }
        if any(vocab[j] != v for j, v in opts.items()):
            raise ValueError("Unseen panel")
        r = truth[i - 1]
        obj = cap.old.structure(json.loads(r["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(r)))
        cat = prev.prev.verify.Refined()
        t = cat.index(obj)
        scores = {}
        proofs = {}
        initial = set(b["proposals"]["balanced"]["kept"])
        for arm in ARMS:
            owner = b if arm == "balanced" else a
            scores[arm], proofs[arm] = prev.evaluate(
                owner, arm, opts, bank, gold, cat, t
            )
            if arm == "balanced":
                if scores[arm] != c["scores"][arm] or proofs[arm] != c["proofs"][arm]:
                    raise ValueError("Baseline drift")
            elif (
                not initial.issubset(a["proposals"][arm]["kept"])
                or scores[arm]["pruned"]
                or (
                    scores["balanced"]["support"]
                    and not (scores[arm]["support"] or scores[arm]["unknown"])
                )
            ):
                raise ValueError("Lost previous candidates")
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "proofs": proofs,
            **{k: c[k] for k in ("group", "novel", "unseen")},
        }


def gate(a, b):
    z = b["bundle"]["support"]
    return int(
        z >= 10
        and z >= b["balanced"]["support"] + 2
        and z > b["refill"]["support"]
        and all(
            a["bundle"][k] >= a["balanced"][k] for k in ("first_exact", "first_amount")
        )
        and not any(v["unknown"] for v in a.values())
    )


def tables(result):
    out = []
    pairs = []
    cells = {}
    for tag, n in prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong support")
        cells[tag] = {}
        for arm in ARMS:
            v = [r["scores"][arm] for r in part]
            z = {
                "subset": tag,
                "method": arm,
                "n": n,
                **{k: sum(t[k] for t in v) for k in v[0]},
            }
            out.append(z)
            cells[tag][arm] = z
        pairs.extend(prev.paired_rows(part, tag, ARMS))
    return {
        "beam_bundle.csv": out,
        "beam_bundle_pairs.csv": pairs,
        "beam_bundle_gate.csv": [{"advance": gate(cells["all"], cells["novel"])}],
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
