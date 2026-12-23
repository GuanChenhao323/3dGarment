"""Measure local support, ranked outputs, and instruction recovery independently."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import boundary_beam as src
from experiments.structure import port_capacity as cap
from experiments.structure import shadow_contour_support as prev
from sewable.gen.stitch_program import compact

base = src.base
g = prev.g
STUDY = src.STUDY + "_grade"
PRED = "5d5dfdf250ba92dc0344bdb41454169a2b2d6c2dceb527cd1c721bc959d8786e"
PRIOR = "6aa3ccde5898b9359cf52f0c7b9664b909ee66b0e31f09c4a779622a3a0ccd0a"
METRICS = (
    "support",
    *(
        p + "_" + m
        for p in ("first", "four")
        for m in ("graph", "exact", "direction", "amount")
    ),
)


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": src.protocol(features, paired),
        "capacity": cap.protocol(features, paired, refs),
        "support": prev.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR, prev.GRADE],
    }


def panels(plan):
    parsed, _ = src.model.extract(src.reader.drawing.skeleton(plan))
    return {(p, src.model.untyped(v)) for p, v in parsed.items()}


def pool(a, arm, opts):
    v = a["proposals"][arm]
    ids = set(v["initial"])
    if (
        not set(a["anchor"]).issubset(ids)
        or len(ids) != len(v["initial"])
        or len(ids) > a["budget"]
        or max(Counter(opts[j][0] for j in ids).values()) > 4
        or src.prune(opts, ids) != v["kept"]
        or len(v["plans"]) > 4
    ):
        raise ValueError("Illegal local allocation")
    kept = {opts[j] for j in v["kept"]}
    if len(kept) != len(v["kept"]) or not all(
        panels(x["plan"]).issubset(kept) for x in v["plans"]
    ):
        raise ValueError("Outside local alphabet")
    return kept


def evaluate(a, arm, opts, bank, truth, cat, t):
    v = a["proposals"][arm]
    retained = pool(a, arm, opts)
    found = cap.certify(truth, bank, cap.index(retained, False), False, 1)
    if found["plan"] and cat.index(cap.grade.layout(found["plan"])) != t:
        raise ValueError("Witness failed independent checker")
    result = {
        "budget": a["budget"],
        "initial": len(v["initial"]),
        "kept": len(retained),
        "pruned": len(v["initial"]) - len(retained),
        "cap": v["limit"],
        "empty": int(not v["plans"]),
        "short": int(len(v["plans"]) < 4),
        "unknown": int(found["supported"] < 0),
        "local": found["local"],
        "support": int(found["supported"] > 0),
    }
    ordered = rings(truth, False)
    grade = []
    for item in v["plans"]:
        plan = item["plan"]
        raw = cap.grade.layout(plan)
        key = cat.index(raw)
        quality = match(rings(annotated(raw, ops=plan["operations"]), False), ordered)
        if (quality >= 1) != (key == t) or (quality and found["supported"] == 0):
            raise ValueError("Inconsistent shape")
        grade.append(
            {
                "graph": int(key[0] == t[0]),
                "exact": int(quality >= 1),
                "direction": int(quality >= 3),
                "amount": int(quality == 4),
            }
        )
    for k in ("graph", "exact", "direction", "amount"):
        result["first_" + k] = grade[0][k] if grade else 0
        result["four_" + k] = max((x[k] for x in grade), default=0)
    return result, {"grades": grade, "witness": found}


def rows(features, root, paired, refs, ids):
    ar = src.src.archive
    proposals = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    parent = ar(
        root, src.profiles.STUDY, src.profiles.protocol(features, paired), src.PRED
    )
    prior = ar(root, prev.STUDY, prev.protocol(features, paired, refs), PRIOR)
    groups = ar(
        root, prev.prev.STUDY, prev.prev.protocol(features, paired, refs), prev.GRADE
    )
    truth = cohort(paired, refs)
    raw, bank = src.model.train(paired, 10000)
    vocab = sorted({(p, src.model.untyped(v)) for p, v in raw})
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = proposals, parent, prior, groups
        a, b, c, d = [checked(*v, i) for v in archives]
        if (
            a["input"] != parent[1][f]
            or c["input"] != groups[1][f]
            or any(c[k] != d[k] for k in ("novel", "unseen"))
        ):
            raise ValueError("Unaligned")
        opts = {int(j): (p, tuple(map(tuple, v))) for j, (p, v) in a["panels"].items()}
        if any(vocab[j] != v for j, v in opts.items()):
            raise ValueError("Unexpected panel")
        plans = b["menus"]["typed"]["named"]["plans"]
        pool0 = set.union(*(panels(p) for p in plans))
        if (
            {opts[j] for j in a["anchor"]} != panels(plans[0])
            or len(pool0) != a["budget"]
            or pool(a, "whole", opts) != pool0
        ):
            raise ValueError("Wrong baseline")
        ref = truth[i - 1]
        obj = cap.old.structure(json.loads(ref["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(ref)))
        cat = prev.verify.Refined()
        target = cat.index(obj)
        scores = {}
        proofs = {}
        for arm in src.ARMS:
            scores[arm], proofs[arm] = evaluate(a, arm, opts, bank, gold, cat, target)
        exact = c["scores"]["exact_available"]
        if exact and not scores["whole"]["support"] and not scores["whole"]["unknown"]:
            raise ValueError("Dropped known layout")
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "group": d["group"],
            "novel": d["novel"],
            "unseen": d["unseen"],
            "old": exact,
            "scores": scores,
            "proofs": proofs,
        }


def gate(a, b):
    x = b["balanced"]["support"]
    return int(
        x >= 10
        and x >= b["whole"]["support"] + 3
        and x > b["raw"]["support"]
        and all(a["balanced"][k] >= a["whole"][k] for k in ("support", "first_exact"))
        and not any(v["unknown"] for v in a.values())
    )


def paired_rows(part, tag, arms=src.ARMS):
    tests = [(m, n, k) for j, m in enumerate(arms) for n in arms[:j] for k in METRICS]
    delta = np.array(
        [[r["scores"][m][k] - r["scores"][n][k] for m, n, k in tests] for r in part]
    )
    ci = cluster([r["group"] for r in part], delta)
    return [
        {
            "subset": tag,
            "method": m,
            "control": n,
            "metric": k,
            "n": len(part),
            "gain": int(sum(v > 0)),
            "loss": int(sum(v < 0)),
            **d,
        }
        for (m, n, k), v, d in zip(tests, delta.T, ci, strict=True)
    ]


def tables(result):
    out = []
    pairs = []
    cells = {}
    for tag, n in g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if (
            len(part) != n
            or sum(r["old"] for r in part)
            != {"all": 239, "unseen": 16, "novel": 7}[tag]
        ):
            raise ValueError("Changed reference support")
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
        pairs.extend(paired_rows(part, tag))
    return {
        "boundary_beam.csv": out,
        "boundary_beam_pairs.csv": pairs,
        "boundary_beam_gate.csv": [{"advance": gate(cells["all"], cells["novel"])}],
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
