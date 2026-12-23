"""Independently grade all regional layouts and compare with the two S84 controls."""

import argparse
import json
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

from experiments.structure import grade_ring_cross as prior
from experiments.structure import predict_regional_panels as src
from sewable.gen.stitch_program import compact

base = src.base
cap = prior.cap
STUDY = src.STUDY + "_grade"
PRED = "4529b0fa05948912a225b3b57405c1a9077f4fa612977567cfad369b5b5c55df"
PRIOR = "51db1c0dddfc3f6cac91efdca275322615f8e07e53ce954f9a046c5aa1e5ac31"
METRICS = tuple(
    f"{p}_{m}"
    for p in ("first", "four")
    for m in ("graph", "exact", "direction", "amount")
)
ALIGNED = src.ARMS[:-1]
CONTEXT = ("old_old", "pair_pair")
ALL = src.ARMS + CONTEXT


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "pred": PRED,
        "pred_protocol": src.protocol(features, paired),
        "prior": PRIOR,
        "prior_protocol": prior.protocol(features, paired, refs),
    }


def summarize(proposal, grades):
    out = {
        "cap": proposal["limit"],
        "empty": int(not grades),
        "short": int(len(grades) < 4),
    }
    for m in ("graph", "exact", "direction", "amount"):
        out["first_" + m] = grades[0][m] if grades else 0
        out["four_" + m] = max((v[m] for v in grades), default=0)
    return out


def evaluate(proposal, bank, vocab, gold, cat, target):
    grades = []
    ranked = []
    keys = []
    truth = rings(gold, False)
    for item in proposal["plans"]:
        plan = item["plan"]
        src.reader.verify(plan, bank)
        panels = prior.prev.panels(plan)
        if not panels.issubset(vocab):
            raise ValueError("Unknown panel")
        ranked.append(item["score"])
        keys.append(tuple(sorted((p, src.beam.cycle(v)) for p, v in panels)))
        raw = cap.grade.layout(plan)
        key = cat.index(raw)
        q = match(rings(annotated(raw, ops=plan["operations"]), False), truth)
        if (q >= 1) != (key == target):
            raise ValueError("Boundary check disagreement")
        grades.append(
            {
                "graph": int(key[0] == target[0]),
                "exact": int(q >= 1),
                "direction": int(q >= 3),
                "amount": int(q == 4),
            }
        )
    if (
        ranked != sorted(ranked, reverse=True)
        or len(keys) != len(set(keys))
        or len(ranked) > 4
    ):
        raise ValueError("Invalid ranked list")
    return summarize(proposal, grades), grades


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    grades = ar(root, prior.STUDY, prior.protocol(features, paired, refs), PRIOR)
    fixed = ar(root, src.reader.STUDY, src.reader.protocol(features, paired), src.PRED)
    if digest(pred[0] / "fit.json") != pred[1]["fit.json"]:
        raise ValueError("Changed fit")
    raw, bank = src.model.train(paired, 10000)
    vocab = {(p, src.model.untyped(v)) for p, v in raw}
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, grades, fixed
        y, a, b = [checked(*v, i) for v in archives]
        if (
            y["fit"] != pred[1]["fit.json"]
            or y["input"] != fixed[1][f]
            or b["input"] != a["input"][0]
        ):
            raise ValueError("Archive mismatch")
        choices = src.reader.unpack(b["entries"], bank)
        ref = truth[i - 1]
        obj = cap.old.structure(json.loads(ref["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(ref)))
        cat = prior.prev.prev.verify.Refined()
        target = cat.index(obj)
        scores = {}
        proofs = {}
        for m in src.ARMS:
            scores[m], proofs[m] = evaluate(
                y["proposals"][m], choices, vocab, gold, cat, target
            )
        for m in CONTEXT:
            scores[m] = {k: a["scores"][m][k] for k in scores["group"]}
            proofs[m] = a["grades"][m]
            if scores[m] != summarize({"limit": scores[m]["cap"]}, proofs[m]):
                raise ValueError("Control drift")
        yield {
            "rank": i,
            "input": [x[1][f] for x in archives],
            "scores": scores,
            "proofs": proofs,
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def gate(full, novel, union):
    g = full["group"]
    a = full["global"]
    hits = {m: novel[m]["first_graph"] for m in src.ARMS}
    go = (
        hits["group"] >= hits["global"] + 3
        and all(hits["group"] > hits[m] for m in ("shared", "random", "shift"))
        and g["first_exact"] >= a["first_exact"] - 5
        and g["first_amount"] >= a["first_amount"]
        and not any(full[m]["cap"] for m in src.ARMS)
    )
    return {
        "advance": int(go),
        "complement": int(
            not go and union["first_graph"] >= max(hits[m] for m in ALIGNED) + 3
        ),
        "proposal_gap": int(2 * union["four_graph"] < union["n"]),
    }


def tables(result):
    out = []
    pairs = []
    union = []
    cells = {}
    for tag, n in prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        h = {"subset": tag, "n": n}
        cells[tag] = {}
        for m in ALL:
            v = [r["scores"][m] for r in part]
            z = {**h, "method": m, **{k: sum(r[k] for r in v) for k in v[0]}}
            cells[tag][m] = z
            out.append(z)
        upper = {
            **h,
            **{
                k: sum(max(r["scores"][m][k] for m in ALIGNED) for r in part)
                for k in METRICS
            },
        }
        union.append(upper)
        tests = [(m, k) for m in ALL if m != "group" for k in METRICS]
        diff = np.array(
            [
                [r["scores"]["group"][k] - r["scores"][m][k] for m, k in tests]
                for r in part
            ]
        )
        ci = cluster([r["group"] for r in part], diff)
        pairs.extend(
            {
                **h,
                "control": m,
                "metric": k,
                "gain": int(sum(x > 0)),
                "loss": int(sum(x < 0)),
                **z,
            }
            for (m, k), x, z in zip(tests, diff.T, ci, strict=True)
        )
    return {
        "regional_panels.csv": out,
        "regional_panels_pairs.csv": pairs,
        "regional_panels_union.csv": union,
        "regional_panels_gate.csv": [
            gate(
                cells["all"],
                cells["novel"],
                next(x for x in union if x["subset"] == "novel"),
            )
        ],
    }


def calibration(meta):
    grams = {
        m: {p: np.asarray(z) for p, z in g.items()} for m, g in meta["gram"].items()
    }
    mix = src.fit.calibrate(grams)
    out = []
    for name, weights in mix.items():
        if {p: w.tolist() for p, w in weights.items()} != meta["weights"][name]:
            raise ValueError("Changed weights")
        a = np.stack(list(weights.values()))
        if a.min() < 0 or not np.allclose(a.sum(1), 1):
            raise ValueError("Invalid mixture")
        r = {
            "method": name,
            "slots": len(a),
            "families": meta["families"],
            **{
                key + "_ppm": round(1e6 * float(t))
                for key, t in zip(src.fit.REGIONS, a.mean(0), strict=True)
            },
        }
        for m, mat in grams.items():
            err = sum(w @ mat[p] @ w for p, w in weights.items()) / (
                len(a) * len(meta["sample"])
            )
            r[m + "_loss_ppm"] = round(1e6 * float(err))
        out.append(r)
    return out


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
    if not first:
        reports["regional_panels_fit.csv"] = calibration(
            read(root / src.STUDY / "fit.json")
        )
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
