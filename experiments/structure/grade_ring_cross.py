"""Verify fixed candidate banks, isolate recoveries and audit all nine policies."""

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

from experiments.structure import grade_ring_credit as earlier
from experiments.structure import ring_cross as src
from sewable.gen.stitch_program import compact

base = src.base
prev = earlier.prev
cap = earlier.cap
STUDY = src.STUDY + "_grade"
PRED = "e317c3b7d5c04e30c2361f9492d7cd38dca115568b9edf41e2f464e326dd9e2e"
PRIOR = "3299261e9be4f036d876e06812cd7644fb7a9c6fb8c207f378f6d0ec9a8e75c9"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": src.protocol(features, paired),
        "prior": earlier.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR],
    }


def effects(old, new):
    gain = new["first_exact"] * (1 - old["first_exact"])
    loss = old["first_exact"] * (1 - new["first_exact"])
    return {
        "gain_new": gain * (1 - old["support"]),
        "gain_kept": gain * old["support"],
        "loss_removed": loss * (1 - new["support"]),
        "loss_kept": loss * new["support"],
    }


def first(r):
    return r["plans"][0]["plan"] if r["plans"] else None


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    panels = ar(root, src.source.STUDY, src.source.protocol(features, paired), src.PRED)
    prior = ar(root, earlier.STUDY, earlier.protocol(features, paired, refs), PRIOR)
    _, bank = src.model.train(paired, 10000)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, panels, prior
        a, b, c = [checked(*v, i) for v in archives]
        if not a["input"] == panels[1][f] == c["input"][0] or set(
            a["proposals"]
        ) != set(src.ARMS):
            raise ValueError("Wrong source")
        opts = {int(j): (p, tuple(map(tuple, v))) for j, (p, v) in b["panels"].items()}
        r = truth[i - 1]
        obj = cap.old.structure(json.loads(r["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(r)))
        cat = prev.prev.verify.Refined()
        t = cat.index(obj)
        scores = {}
        proofs = {}
        plans = a["proposals"]
        for m in src.ARMS:
            pool, policy = m.split("_")
            baseline = b["proposals"][pool]
            if any(plans[m][k] != baseline[k] for k in ("initial", "kept")):
                raise ValueError("Bank drift")
            z, proof = prev.evaluate(
                {**b, "proposals": plans}, m, opts, bank, gold, cat, t
            )
            if proof["witness"] != c["proofs"][pool]["witness"]:
                raise ValueError("Reference support drift")
            if pool == policy and (
                plans[m] != baseline
                or z != c["scores"][pool]
                or proof != c["proofs"][pool]
            ):
                raise ValueError("Changed diagonal")
            scores[m] = z
            proofs[m] = proof["grades"]
        for m in src.ARMS:
            pool, policy = m.split("_")
            scores[m].update(effects(scores["old_old"], scores[m]))
            scores[m].update(
                changed=int(first(plans[m]) != first(plans["old_old"])),
                bank_changed=int(first(plans[m]) != first(plans["old_" + policy])),
                score_changed=int(first(plans[m]) != first(plans[pool + "_old"])),
            )
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "grades": proofs,
            **{k: c[k] for k in ("group", "novel", "unseen")},
        }


def gate(a, b):
    return int(
        b["plain_old"]["support"] >= 10
        and b["plain_old"]["first_exact"] >= b["old_old"]["first_exact"]
        and all(
            a["plain_old"][k] >= a["old_old"][k] + 5
            for k in ("first_exact", "first_amount")
        )
    )


def tables(result):
    out = []
    oracle = []
    tables = {}
    cells = {}
    for tag, n in prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Denominator drift")
        cells[tag] = {}
        for m in src.ARMS:
            v = [r["scores"][m] for r in part]
            z = {
                "subset": tag,
                "method": m,
                "n": n,
                **{k: sum(t[k] for t in v) for k in v[0]},
            }
            out.append(z)
            cells[tag][m] = z
        tables["ring_cross_pairs_" + tag + ".csv"] = prev.paired_rows(
            part, tag, src.ARMS
        )
        oracle.append(
            {
                "subset": tag,
                "n": n,
                **{
                    k: sum(max(r["scores"][m][k] for m in src.ARMS) for r in part)
                    for k in prev.METRICS
                    if k.startswith("first_") or k == "support"
                },
            }
        )
    return {
        **tables,
        "ring_cross.csv": out,
        "ring_cross_union.csv": oracle,
        "ring_cross_gate.csv": [{"advance": gate(cells["all"], cells["novel"])}],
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
