"""Independent checks on whole and marginal commands from the same training pool."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_parallel_commands as old
from experiments.structure import program_vote as pred

grader = old.grader
src = pred.src
store = pred.store
STUDY = "grade_program_vote"
ARCHIVES = {
    pred.STUDY: "7df634a337408bdde37480ca56547a369da4b4c9a3de1bf237be151a87e073e6",
    "fidelity_survival": old.ARCHIVES["fidelity_survival"],
}
MODES = (*pred.MODES, "lookup", "independent")
BINS = ("rejected", "unseen", "single", "many")
FIELDS = (
    *old.METRICS,
    "generation_rejected",
    "solver_failed",
    "complete",
    "repair",
    "harm",
    "over",
    "lost",
    "reassigned",
    "own",
)


def select(r):
    return {k: r[k] for k in FIELDS}


def assess(text, item, history, proposal, ref):
    b = history["results"]
    lookup = select(b["geometry_procedure"])
    scores = {"lookup": lookup, "independent": select(b["program_emitted"])}
    scores.update({k: lookup for k in pred.MODES})
    if (proposal is None) != bool(lookup["generation_rejected"]):
        raise ValueError("Rejection drift")
    if proposal is None:
        return {"bin": "rejected", "scores": scores}
    n = proposal["support"]
    category = "many" if n > 1 else "single" if n else "unseen"
    info = proposal.get("info", {})
    owners = proposal["owners"]
    details = {
        "bin": category,
        "scores": scores,
        "support": n,
        "changes": proposal["changed"],
        "owners": owners,
        "distinct": info.get("distinct", 0),
        "diff_support": int(info.get("max_support", 0) > info.get("sum_support", 0)),
    }
    if not proposal["solutions"]:
        if any(x != "lookup" for x in owners.values()):
            raise ValueError("Wrong reuse")
        return details
    if not n:
        raise ValueError("Unsupported intervention")
    original = pred.prior.unwrap(item, "procedure")
    cache = {"lookup": original, **proposal["solutions"]}
    # The original multi-policy grader accepts three different command
    # streams. Bind each to its own slot. Never use the slots' lookup metadata.
    slots = ("length", "procedure", "emitted")
    variants = {"equal": pred.prior.unwrap(item, "equal")}
    for name, m in zip(slots, pred.MODES, strict=True):
        variants[name] = cache[owners[m]]
    obj = json.loads(text)
    codes = pred.peers.pack(obj, variants["emitted"]["operations"])
    bundle = src.compact({**obj, "relations": codes})
    rows, proof = grader.assess(
        bundle, "program", {**item, "variants": variants}, grader.reference(ref)
    )
    if select(rows["equal"]) != select(b["geometry_equal"]) or src.compact(
        proof["initial"]
    ) != src.compact(history["proof"]["geometry"]["initial"]):
        raise ValueError("Changed drawing")
    for m, name in zip(pred.MODES, slots, strict=True):
        x = select(rows[name])
        if (owners[m] == "lookup" and x != lookup) or x["complete"] != lookup[
            "complete"
        ]:
            raise ValueError("Replayed lookup or correspondence changed")
        scores[m] = x
    details["proof"] = proof
    return details


def sign(p, q):
    n = p + q
    return round(1e6 * min(1, 2 * sum(comb(n, k) for k in range(min(p, q) + 1)) / 2**n))


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Wrong sample count")
    totals = []
    support = []
    for k in MODES:
        for b in ("all", *BINS):
            sub = [r for r in rows if b == "all" or r["bin"] == b]
            t = {"method": k, "support": b, "n": len(sub)}
            for m in FIELDS:
                values = [r["scores"][k][m] for r in sub]
                t[m] = (
                    round(sum(values) / max(len(values), 1))
                    if m.endswith("_ppm")
                    else sum(values)
                )
            t["changed"] = sum(r.get("changes", {}).get(k, 0) for r in sub)
            t["affected"] = sum(r.get("changes", {}).get(k, 0) > 0 for r in sub)
            totals.append(t)
    for b in BINS:
        group = [r for r in rows if r["bin"] == b]
        support.append(
            {
                "support": b,
                "n": len(group),
                "multiple": sum(r.get("distinct", 0) > 1 for r in group),
                "whole_over_sum": sum(r.get("diff_support", 0) for r in group),
                "whole_vs_marginal": sum(
                    r.get("owners", {}).get("whole")
                    != r.get("owners", {}).get("marginal")
                    for r in group
                ),
                "whole_vs_sum": sum(
                    r.get("owners", {}).get("whole") != r.get("owners", {}).get("sum")
                    for r in group
                ),
            }
        )
    labels = [r["group"] for r in rows]
    pairs = []
    mat = []
    for k in (*pred.MODES[:2], "lookup", "independent"):
        for m in old.PASS:
            diff = np.array(
                [r["scores"]["whole"][m] - r["scores"][k][m] for r in rows], dtype=int
            )
            gain = int(sum(diff > 0))
            loss = int(sum(diff < 0))
            mat.append(diff)
            pairs.append(
                {
                    "control": k,
                    "metric": m,
                    "gain": gain,
                    "loss": loss,
                    "image_sign_ppm": sign(gain, loss),
                }
            )
    for row, t in zip(pairs, cluster(labels, np.column_stack(mat)), strict=True):
        if t["groups"] != 325:
            raise ValueError("Different contour groups")
        row.update(
            {
                k: t[k]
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
        row["group_sign_ppm"] = sign(row["positive"], row["negative"])
    return {
        "program_vote_scores.csv": totals,
        "program_vote_pairs.csv": pairs,
        "program_vote_support.csv": support,
    }


def run(root, val, adr, refs, full, published):
    hashes, get, _, cases, texts, truth = src.load_sources(val, adr, refs)
    cfg = read(root / pred.STUDY / "protocol.json")
    if not (
        cfg["bank"] == digest(root / (pred.STUDY + "_bank") / "done.json")
        and cfg["draw"] == hashes["draw8"]
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
    ):
        raise ValueError("Changed proposal")
    tag = {
        "spec": digest(pred.SPEC),
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "draw": hashes,
        "refs": digest(refs),
        "modules": [digest(Path(m.__file__)) for m in (store, pred, old)],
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
        p, h = items
        d, g, dep = get(i)
        ref = truth[i - 1]
        if (
            p["draw"] != dep["draw8"]
            or h["matched"] != dep
            or any(
                cases[i - 1][k] != ref[k] for k in ("design_id", "garment_id", "images")
            )
        ):
            raise ValueError("Unpaired inputs")
        return {
            "group": h["group"],
            **assess(
                texts["geometry"][i - 1], d["drawings"]["geometry"], g, p["result"], ref
            ),
        }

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
