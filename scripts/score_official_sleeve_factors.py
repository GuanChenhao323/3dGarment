"""Grade trained bilateral gather estimates against the completed official decoder on the same drafts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from evaluate_contextual_seam_lengths import selected_rows
from evaluate_frozen_repair import load_completed
from fit_bilateral_sleeve_factors import posterior_factors
from infer_shared_construction_factors import oriented_lengths, view_identity
from prepare_recovered_drapes import record_json
from sewable.core.constraints import GATHER_MIN
from transfer_sleeve_witnesses import cap_edges


def run(a):
    meta, preds = load_completed(a.decoded)
    cm, _ = load_completed(a.clean)
    if any(meta[k] != cm[k] for k in ("ids", "revision", "config_sha256")):
        raise ValueError("Different official decoding protocols")
    ids = set(meta["ids"])
    clean, data = [selected_rows(m["records"], None, ids) for m in (cm, meta)]
    fit = json.loads(a.fit.read_text())
    if {r["design_id"] for r in clean.values()} & set(fit["designs"]):
        raise ValueError("Training overlap")
    view = view_identity(data)
    if a.match:
        twin = json.loads(a.match.read_text())
        if twin["view"] != view or twin["ids"] != meta["ids"]:
            raise ValueError("Different checkpoint inputs")
    arms = (
        "generator",
        "length",
        "same_sleeve",
        "median_all_four",
        "shared_model",
        "separate_model",
        "mixture_model",
    )
    counts = Counter()
    rows = []
    for rid in meta["ids"]:
        cr, dr = clean[rid], data[rid]
        cg = json.loads(cr["geometry_text"])
        g = json.loads(dr["geometry_text"])
        if cr["messages"][-1] != dr["messages"][-1]:
            raise ValueError("Different construction references")
        group = cap_edges(cg)
        if not group:
            continue
        if group != cap_edges(g):
            raise ValueError("Different observed sleeve connectivity")
        role = min(
            group, key=lambda k: hashlib.sha256(json.dumps([rid, k]).encode()).digest()
        )
        i = list(group).index(role)
        e = group[role]
        key = pair(*e)
        truth = relations(cr["messages"][-1]["content"][0]["text"]).get(key, [])
        if len(truth) != 1:
            continue
        ref = truth[0]
        counts["targets"] += 1
        try:
            labels = relations(preds[rid]["text"])
        except (ValueError, KeyError, TypeError, IndexError):
            labels = {}
            counts["parse_failures"] += 1
        guess = labels.get(key, [])
        base = guess[0] if len(guess) == 1 else []
        estimates = {arm: base for arm in arms}
        ld = oriented_lengths(g)
        lc = oriented_lengths(cg)
        x, y = ld[e]
        estimates["length"] = length_relation(*map(list, e), x, y)
        directed = lambda ed: len(labels.get(pair(*ed), [])) == 1 and labels[pair(*ed)][
            0
        ][:3] == ["gather", list(ed[0]), list(ed[1])]
        obs = [ld[ed][0] / ld[ed][1] for ed in group.values()]
        if (
            directed(e)
            and directed(list(group.values())[i ^ 1])
            and obs[i ^ 1] >= 1 + GATHER_MIN
        ):
            estimates["same_sleeve"] = [*base[:3], round(obs[i ^ 1], 4)]
        available = all(directed(ed) for ed in group.values())
        post = None
        if available:
            choices, post = posterior_factors(obs, i, fit)
            choices["median_all_four"] = round(float(np.median(obs)), 4)
            for arm, val in choices.items():
                if val >= 1 + GATHER_MIN:
                    estimates[arm] = [*base[:3], val]
        if ref[:3] != ["gather", list(e[0]), list(e[1])]:
            if ref[0] != "gather":
                counts["non_gather"] += 1
                for arm, v in estimates.items():
                    counts[arm + "_false_gather"] += bool(v and v[0] == "gather")
            continue
        r = ref[3]
        la, short = lc[e]
        if abs(la / r - short) > 3:
            continue
        broken = abs(x / r - y) > 3
        counts["valid_gather"] += 1
        counts["broken"] += broken
        counts["available"] += available
        scores = {
            a: bool(v and v[:3] == ref[:3] and abs(short * r / v[3] - short) <= 3)
            for a, v in estimates.items()
        }
        for arm, ok in scores.items():
            counts[arm + "_pass"] += ok
            counts[arm + "_broken_pass"] += ok and broken
            counts[arm + "_gain"] += ok and not scores["generator"]
            counts[arm + "_loss"] += scores["generator"] and not ok
        rows.append(
            {
                "id": rid,
                "design": cr["design_id"],
                "edge": list(map(list, e)),
                "broken": broken,
                "available": available,
                "posterior": post,
                "scores": scores,
            }
        )
    record_json(
        a.out,
        {
            "ids": meta["ids"],
            "adapter": meta["adapter_sha256"],
            "view": view,
            "fit": hashlib.sha256(a.fit.read_bytes()).hexdigest(),
            "decoder": hashlib.sha256(
                (a.decoded / "batch_protocol.json").read_bytes()
            ).hexdigest(),
            "predictions": hashlib.sha256(
                (a.decoded / "raw.jsonl").read_bytes()
            ).hexdigest(),
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "counts": dict(counts),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("decoded", "clean", "fit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--match", type=Path)
    run(p.parse_args())
