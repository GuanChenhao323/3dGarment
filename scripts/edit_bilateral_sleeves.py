"""Replay dimensional edits on the full predicted graph with learned or geometric sleeve amounts."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from calibrate_seam_residuals import relations
from confirm_sleeve_edits import grade
from evaluate_contextual_seam_lengths import selected_rows
from fit_bilateral_sleeve_factors import posterior_factors
from infer_shared_construction_factors import oriented_lengths, view_identity
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from propagate_mirrored_gather import propagate_sleeve_cap
from repair_with_contextual_amounts import repair_from_peer_amount
from score_repair_geometry import samples
from summarize_confirmed_edits import edit_outcome
from transfer_sleeve_witnesses import cap_edges
from compare_visible_repairs import pair
from sewable.core.constraints import GATHER_MIN


def run(a):
    full = set(json.loads(a.full.read_text())["ids"])
    parent = json.loads((a.edits / "protocol.json").read_text())
    rep = json.loads(a.repair_roster.read_text())
    data, preds = [selected_rows(f, None, full) for f in (a.damaged, a.predictions)]
    signature = hashlib.sha256(
        json.dumps([(k, v["text"]) for k, v in sorted(preds.items())]).encode()
    ).hexdigest()
    if (
        signature != parent["predictions"]
        or view_identity(data) != rep["damage"]
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != parent["weights"]
    ):
        raise ValueError("Different edit inputs")
    models, train = load(a.weights)
    fit = json.loads(a.fit.read_text())
    if {r["design_id"] for r in data.values()} & (
        set(train["designs"]) | set(fit["designs"])
    ):
        raise ValueError("Training overlap")
    arms = (
        "original",
        "median_all_four",
        "same_sleeve",
        "shared_model",
        "separate_model",
        "mixture_model",
    )
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "arms": list(arms),
            "ids": parent["ids"],
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "edits": hashlib.sha256(
                (a.edits / "protocol.json").read_bytes()
            ).hexdigest(),
            "fit": hashlib.sha256(a.fit.read_bytes()).hexdigest(),
        },
    )
    for rid in parent["ids"][: a.limit]:
        fn = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        if (a.out / fn).exists():
            continue
        reference = json.loads((a.edits / fn).read_text())
        if reference["id"] != rid:
            raise ValueError("Wrong edit trace")
        original = reference["arms"].get("original", [])
        row = {
            "id": rid,
            "eligible": bool(reference["eligible_gathers"]),
            "supported": False,
            "arms": {arm: original for arm in arms},
        }
        if not row["eligible"]:
            record_json(a.out / fn, row)
            continue
        cad = data[rid]["geometry_text"]
        geo = json.loads(cad)
        group = cap_edges(geo)
        key = tuple(map(tuple, reference["pair"]))
        role = next((k for k, e in group.items() if pair(*e) == key), None)
        if role is None:
            record_json(a.out / fn, row)
            continue
        pred = preds[rid]["text"]
        try:
            labels = relations(pred)
        except (ValueError, KeyError, TypeError, IndexError):
            labels = {}
        if not all(
            len(labels.get(pair(*e), [])) == 1
            and labels[pair(*e)][0][:3] == ["gather", list(e[0]), list(e[1])]
            for e in group.values()
        ):
            record_json(a.out / fn, row)
            continue
        raw, graph = decode(pred, cad)
        truth = data[rid]["messages"][-1]["content"][0]["text"]
        ref, oracle = decode(truth, cad)
        if not np.array_equal(samples(raw), samples(ref)):
            raise ValueError("Different input coordinates")
        edge = group[role]
        long, short = edge
        target = relations(truth)[key][0]
        if target[:3] != ["gather", list(long), list(short)]:
            record_json(a.out / fn, row)
            continue
        old, _ = proposed(
            raw, geo, {}, models, "geometry", implicated_edges(geo, labels)
        )
        fixed = repair_from_peer_amount(raw, geo, labels, models, old, "quieter_peer")
        lengths = oriented_lengths(geo)
        obs = [lengths[e][0] / lengths[e][1] for e in group.values()]
        i = list(group).index(role)
        candidates, post = posterior_factors(obs, i, fit)
        candidates.update(
            median_all_four=round(median(obs), 4), same_sleeve=round(obs[i ^ 1], 4)
        )
        row.update(supported=True, posterior=post)

        def evaluate(g):
            return [
                grade(
                    fixed,
                    g,
                    oracle,
                    short,
                    long,
                    target[3],
                    raw.edge(short).length() + d,
                )
                for d in (0, 5)
            ]

        replay = evaluate(graph)
        if len(original) != 2 or any(
            any(
                r[k] != s[k]
                for k in ("accepted", "program", "target", "reason", "retry")
            )
            or max(abs(r[k] - s[k]) for k in ("long_mm", "short_mm")) > 1e-4
            for r, s in zip(original, replay)
        ):
            raise ValueError("Original edits did not reproduce")
        cache = {json.dumps(graph.to_json(), sort_keys=True): original}
        for arm, ratio in candidates.items():
            if ratio < 1 + GATHER_MIN:
                continue
            g, changes = propagate_sleeve_cap(fixed, graph, graph, edge, ratio, True)
            if not changes:
                continue
            sig = json.dumps(g.to_json(), sort_keys=True)
            if sig not in cache:
                cache[sig] = evaluate(g)
            row["arms"][arm] = cache[sig]
        record_json(a.out / fn, row)


def score(folder):
    meta = json.loads((folder / "protocol.json").read_text())
    rows = []
    for rid in meta["ids"]:
        fn = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        r = json.loads((folder / fn).read_text())
        if rid != r["id"]:
            raise ValueError("Wrong target")
        if r["eligible"]:
            rows.append(r)
    summary = {}
    for k, ss in [("all", rows), ("supported", [r for r in rows if r["supported"]])]:
        if not ss:
            continue
        aa = {}
        for a in meta["arms"]:
            val = np.array([edit_outcome(r["arms"][a]) == "passed" for r in ss], int)
            base = np.array(
                [edit_outcome(r["arms"]["original"]) == "passed" for r in ss], int
            )
            aa[a] = {
                "both": int(val.sum()),
                "gained": int((val > base).sum()),
                "lost": int((val < base).sum()),
            }
        summary[k] = {"n": len(ss), "arms": aa}
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    for k in (
        "full",
        "edits",
        "repair-roster",
        "weights",
        "fit",
        "damaged",
        "predictions",
        "out",
    ):
        r.add_argument("--" + k, type=Path, required=True)
    r.add_argument("--limit", type=int)
    s = sub.add_parser("score")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        record_json(a.out, score(a.run))
