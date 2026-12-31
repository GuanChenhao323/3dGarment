"""Evaluate inferred and declared training requests at identical neighbor indices."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import measured_program_vote as src
from experiments.structure import program_availability as avail

prev = src.prev
pred = prev.pred
base = pred.src
store = pred.store
gr = prev.grader
STUDY = "grade_measured_program_vote"
ARCHIVES = {
    src.STUDY: "b1d8067552e4880b647b512ce1f00ca66e6eb3a72313207d80d3f31eaf947e9a",
    pred.STUDY: avail.ARCHIVES[pred.STUDY],
    prev.STUDY: avail.ARCHIVES[prev.STUDY],
}
MODES = ("declared", "measured", "procedure", "length")
METRICS = (
    *prev.old.PASS,
    "correct",
    "kind",
    "side",
    "repair",
    "harm",
    "solver_failed",
    "iou_ppm",
    "f1_ppm",
)


def assess(text, item, history, measured, proposal, grade, ref):
    old = history["results"]
    original = old["geometry_length"]
    declared = grade["scores"]["whole"]
    d = {**declared, "kind": 0, "side": 0}
    b = {
        "declared": d,
        "measured": original,
        "procedure": old["geometry_procedure"],
        "length": original,
    }
    proof = {}
    if original["generation_rejected"]:
        if measured or proposal or grade["bin"] != "rejected":
            raise ValueError("Rejection")
    else:
        if not (
            measured["support"] == proposal["support"]
            and measured.get("info", {}).get("selected")
            == proposal.get("info", {}).get("selected")
        ):
            raise ValueError("Changed neighbors")
        links = history["proof"]["geometry"]["initial"]
        truth = gr.reference(ref)
        owner = proposal["owners"]["whole"]
        saved = (
            pred.prior.unwrap(item, "procedure")
            if owner == "lookup"
            else proposal["solutions"][owner]
        )
        acc = gr.score(
            gr.expected(*truth),
            json.loads(text)["stitches"],
            saved["operations"],
            links,
        )["all"]
        if acc["three"] != d["correct"] or acc["full_rule"] != d["full_rule"]:
            raise ValueError("Changed supervision")
        d.update(kind=acc["kind"], side=acc["side"])
        if "solution" in measured:
            variants = {k: pred.prior.unwrap(item, k) for k in ("equal", "length")}
            variants["procedure"] = measured["solution"]
            result, proof = gr.assess(
                text, "geometry", {**item, "variants": variants}, truth
            )
            if base.compact(proof["initial"]) != base.compact(links) or any(
                result["length"][k] != original[k] for k in METRICS
            ):
                raise ValueError("Changed grading")
            b["measured"] = result["procedure"]
    return {
        "scores": {k: {m: r[m] for m in METRICS} for k, r in b.items()},
        "proof": proof,
        "group": grade["group"],
        "bin": grade["bin"],
    }


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Support")
    totals = []
    pairs = []
    diffs = []
    for name in ("all", "supported", "unsupported"):
        sub = [
            r
            for r in rows
            if name == "all"
            or (r["bin"] in ("single", "many")) == (name == "supported")
        ]
        for k in MODES:
            t = {"support": name, "method": k, "n": len(sub)}
            for m in METRICS:
                total = sum(r["scores"][k][m] for r in sub)
                t[m] = round(total / len(sub)) if m.endswith("_ppm") else total
            totals.append(t)
    labels = [r["group"] for r in rows]
    for m in (*prev.old.PASS, "iou_ppm", "f1_ppm"):
        a, b, c, d = [np.array([r["scores"][k][m] for r in rows]) for k in MODES]
        for name, z in (
            ("vote", a - b),
            ("lookup", c - d),
            ("interaction", (a - b) - (c - d)),
        ):
            gain = int(sum(z > 0))
            loss = int(sum(z < 0))
            pairs.append(
                {
                    "metric": m,
                    "contrast": name,
                    "gain": gain,
                    "loss": loss,
                    "image_sign_ppm": prev.sign(gain, loss),
                }
            )
            diffs.append(z / 1e6 if m.endswith("_ppm") else z)
    for r, u in zip(pairs, cluster(labels, np.column_stack(diffs)), strict=True):
        if u["groups"] != 325:
            raise ValueError("Cohort")
        r.update(
            {
                k: u[k]
                for k in (
                    "groups",
                    "positive",
                    "negative",
                    "delta_ppm",
                    "lo_ppm",
                    "hi_ppm",
                )
            }
        )
        r["group_sign_ppm"] = prev.sign(r["positive"], r["negative"])
    return {"measured_vote_scores.csv": totals, "measured_vote_pairs.csv": pairs}


def run(root, val, adr, refs, full, published):
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    cfg = read(root / src.STUDY / "protocol.json")
    if (
        cfg["bank"] != read(root / pred.STUDY / "protocol.json")["bank"]
        or cfg["draw"] != hashes["draw8"]
        or cfg["code"] != digest(Path(src.__file__))
    ):
        raise ValueError("Unpaired bank")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(src.SPEC),
        "archives": ARCHIVES,
        "draw": hashes,
        "refs": digest(refs),
        "modules": [digest(Path(m.__file__)) for m in (store, pred, prev, src)],
        "helpers": signature(
            (
                "grade_stitch_addresses",
                "paired8_transfer",
                "score_rule_recovery",
                "cluster_plan_rules",
                "rematch_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        m, p, b = items
        d, g, dep = get(i)
        ref = truth[i - 1]
        if not (
            m["draw"] == p["draw"] == dep["draw8"]
            and b["input"][pred.STUDY] == sig[pred.STUDY]
            and all(
                cases[i - 1][k] == ref[k] for k in ("design_id", "garment_id", "images")
            )
        ):
            raise ValueError("Unpaired design")
        return assess(
            texts["geometry"][i - 1],
            d["drawings"]["geometry"],
            g,
            m["result"],
            p["result"],
            b,
            ref,
        )

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
