"""Trace repaired, missed and newly damaged seams back to the predicted sewing relation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from calibrate_seam_residuals import relations
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import load
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, guarded_proposal
from sewable.check.seamline import seam_line_residual


def classify(cs, target, clean):
    if len(cs) != 1:
        return "unavailable"
    c = cs[0]
    if c[0] != target[0]:
        return "predicted_" + c[0]
    if c[0] == "seam_equal":
        return "correct_equal"
    if c[1] != target[1]:
        return "wrong_direction"
    la, lb = (clean.edge(tuple(s)).length() for s in c[1:3])
    return (
        "correct_direction_clean_fit"
        if seam_line_residual(c[0], la, lb, c[3]) <= 3
        else "correct_direction_wrong_amount"
    )


def run(a):
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    meta = json.loads((a.run / "protocol.json").read_text())
    ids = set(json.loads(a.roster.read_text())["ids"])
    clean, dam, pred = (
        selected_rows(f, None, ids) for f in (a.clean, a.damaged, a.predictions)
    )
    digest = hashlib.sha256(
        json.dumps([(k, r["text"]) for k, r in sorted(pred.items())]).encode()
    ).hexdigest()
    if (
        digest != meta["predictions"]
        or view_identity(clean) != meta["clean"]
        or view_identity(dam) != meta["damage"]
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != meta["weights"]
    ):
        raise ValueError("Incompatible inputs for guarded repair audit")
    models, _ = load(a.weights)
    counts = Counter()
    events = []
    for rid in meta["ids"]:
        target = clean[rid]["messages"][-1]["content"][0]["text"]
        c, graph = decode(target, clean[rid]["geometry_text"])
        d, _ = decode(target, dam[rid]["geometry_text"])
        geo = json.loads(dam[rid]["geometry_text"])
        truth = relations(target)
        observed = relations(pred[rid]["text"])
        opts = choices(d, geo, observed, models, 10, with_keys=True)
        q, _ = guarded_proposal(d, opts, observed, True)
        cv, _ = valid_seams(c, graph)
        dv, _ = valid_seams(d, graph)
        qv, _ = valid_seams(q, graph)
        fname = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        frozen = json.loads((a.run / fname).read_text())["arms"][
            meta["estimator"] + "_guarded_positive"
        ]
        if len(dv - qv) != frozen["lost"]:
            raise ValueError("Lost-seam replay mismatch")
        recovered = Counter()
        for k in (cv - dv) | (dv - qv):
            if len(truth.get(k, [])) != 1:
                continue
            t = truth[k][0]
            kind = t[0]
            if k in dv:
                event = "lost_pristine_pass" if k in cv else "lost_damage_only_pass"
            else:
                event = "recovered" if k in qv else "missed"
                if k in qv:
                    recovered[kind] += 1
            predicted = classify(observed.get(k, []), t, c)
            counts[event, kind, predicted] += 1
            ls = lambda p: [p.edge(tuple(s)).length() for s in t[1:3]]
            events.append(
                {
                    "id": rid,
                    "pair": k,
                    "event": event,
                    "program": t,
                    "estimated": observed.get(k, []),
                    "classification": predicted,
                    "clean": ls(c),
                    "input": ls(d),
                    "output": ls(q),
                }
            )
        if any(recovered[k] != n for k, n in frozen["recovered"].items()):
            raise ValueError("Recovered-seam replay mismatch")
    record_json(
        a.out,
        {
            "n": len(meta["ids"]),
            "counts": {"|".join(k): v for k, v in sorted(counts.items())},
            "events": events,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "roster", "clean", "damaged", "predictions", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
