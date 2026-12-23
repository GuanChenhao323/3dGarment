"""Assess objective image use, exact cyclic support and fixed-pair score changes."""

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

from experiments.structure import cyclic_evidence as src
from experiments.structure import grade_boundary_beam as prev
from sewable.gen.stitch_program import compact

cap = prev.cap
base = src.base
STUDY = src.STUDY + "_grade"
PRED = "b3d6a0a54032f2462e75806a8634587746fb2d9b710ce96d81190fe89494f064"
PRIOR = "6158a10e1e0eafd86e3d2c5bf499101bf65bf9fadf2f6206fc9f4549fdffc069"
ARMS = src.ARMS


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": src.protocol(features, paired),
        "grade": prev.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR],
    }


def comparison(correct, picked, values):
    diffs = {}
    for p in sorted(set(correct) | set(picked)):
        a, b = correct.get(p), picked.get(p)
        if a == b:
            continue
        diffs[p] = {
            m: (v[str(a)] if a is not None else 0) - (v[str(b)] if b is not None else 0)
            for m, v in values.items()
        }
    shared = sum(d["old"] for p, d in diffs.items() if p in correct and p in picked)
    total = {m: sum(d[m] for d in diffs.values()) for m in src.FIXED}
    exclusive = total["old"] - shared
    if not diffs or total["old"] > 0:
        raise ValueError("Invalid Old optimum")
    info = {
        "old_tie": int(total["old"] == 0),
        "same_slots": int(set(correct) == set(picked)),
        "shared_loss": int(shared < 0),
        "exclusive_loss": int(exclusive < 0),
        "only_shared": int(shared < 0 and exclusive >= 0),
        "only_exclusive": int(exclusive < 0 and shared >= 0),
        "both_loss": int(exclusive < 0 and shared < 0),
        "old_help": int(total["old"] > total["old_shift"]),
        "old_hurt": int(total["old"] < total["old_shift"]),
        "cycle_help": int(total["cycle"] > total["cycle_shift"]),
        "cycle_hurt": int(total["cycle"] < total["cycle_shift"]),
        "cycle_ahead": int(total["cycle"] > 0),
        "cycle_tie": int(total["cycle"] == 0),
        "changed": len(diffs),
        "won": sum(d["old"] > 0 for d in diffs.values()),
        "lost": sum(d["old"] < 0 for d in diffs.values()),
        "tied": sum(d["old"] == 0 for d in diffs.values()),
    }
    return {
        "total": total,
        "shared": shared,
        "exclusive": exclusive,
        "by_slot": diffs,
        "info": info,
    }


def audit(a, opts, scores, witness):
    index = {v: j for j, v in opts.items()}

    def assignment(plan):
        return {p: index[p, v] for p, v in prev.panels(plan)}

    old = a["proposals"]["old"]
    for m in src.FIXED:
        plans = a["proposals"][m]
        values = a["scores"][m]
        if plans["kept"] != old["kept"] or set(values) != set(map(str, old["kept"])):
            raise ValueError("Controls did not share a local bank")
        for entry in plans["plans"]:
            if (
                sum(values[str(j)] for j in assignment(entry["plan"]).values())
                != entry["score"]
            ):
                raise ValueError("Wrong layout score")
    if not witness or scores["old"]["first_exact"]:
        return None
    if old["limit"] or not old["plans"]:
        raise ValueError("Uncertified baseline")
    return comparison(
        assignment(witness), assignment(old["plans"][0]["plan"]), a["scores"]
    )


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
        opts = {int(j): (p, tuple(map(tuple, v))) for j, (p, v) in a["panels"].items()}
        if any(vocab[j] != v for j, v in opts.items()):
            raise ValueError("Unseen panel")
        r = truth[i - 1]
        obj = cap.old.structure(json.loads(r["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(r)))
        cat = prev.prev.verify.Refined()
        t = cat.index(obj)
        scores = {}
        proofs = {}

        if a["proposals"]["old"] != b["proposals"]["balanced"]:
            raise ValueError("Changed first four")
        for m in ARMS:
            scores[m], proofs[m] = prev.evaluate(a, m, opts, bank, gold, cat, t)
            if (
                m in src.FIXED
                and proofs[m]["witness"] != c["proofs"]["balanced"]["witness"]
            ):
                raise ValueError("Changed fixed support")
        if (
            scores["old"] != c["scores"]["balanced"]
            or proofs["old"] != c["proofs"]["balanced"]
        ):
            raise ValueError("Changed prior grade")
        gap = audit(a, opts, scores, proofs["old"]["witness"]["plan"])
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "proofs": proofs,
            "gap": gap,
            **{k: c[k] for k in ("group", "novel", "unseen")},
        }


def gate(a, b):
    old, c = a["old"], a["cycle"]
    select = (
        all(c[k] >= old[k] + 5 for k in ("first_exact", "first_amount"))
        and b["cycle"]["first_exact"] >= b["old"]["first_exact"]
        and c["first_exact"] > a["cycle_shift"]["first_exact"]
    )
    allocate = b["rebuild"]["support"] >= 10 and all(
        a["rebuild"][k] >= old[k] for k in ("first_exact", "first_amount")
    )
    return {"select": int(select), "allocate": int(allocate)}


def tables(result):
    out = []
    pairs = []
    gaps = []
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
        v = [r["gap"]["info"] for r in part if r["gap"]]
        if len(v) != {"all": 132, "unseen": 20, "novel": 7}[tag]:
            raise ValueError("Missing witness")
        gaps.append(
            {"subset": tag, "n": len(v), **{k: sum(t[k] for t in v) for k in v[0]}}
        )
    return {
        "cyclic_evidence.csv": out,
        "cyclic_evidence_pairs.csv": pairs,
        "cyclic_evidence_gaps.csv": gaps,
        "cyclic_evidence_gate.csv": [gate(cells["all"], cells["novel"])],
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
