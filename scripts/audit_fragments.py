"""Retrospective fragment support on the frozen development set. No proposal accuracy claims."""

import argparse
import json
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from seam_fragments import Index, corpus, encode, seal
from summarize_visual_mates import write


def run(features, data, fit, plan, baseline, paired, refs, out, first):
    order, _ = seal(
        out,
        features,
        data,
        fit,
        plan,
        Path(__file__),
        ("score_slots", "diagnose_slots", "stitch_topology"),
    )
    rank = np.argsort(order, axis=1) + 1
    rows = corpus(data)
    from diagnose_slots import truth
    from score_slots import inputs

    if read(baseline / "protocol.json")["source"] != digest(fit / "protocol.json"):
        raise ValueError("Mismatched baseline")
    cases, _, unseen = inputs(paired, refs, baseline)
    if rank.shape != (len(cases), len(rows)):
        raise ValueError("Wrong cohort")
    limit = 8 if first else len(cases)
    record_json(
        out / "grading.json",
        {
            "source": digest(out / "protocol.json"),
            "baseline": digest(baseline / "done.json"),
            "refs": digest(refs),
        },
    )
    saved = [{"rank": i + 1, "unseen": unseen[i]} for i in range(limit)]
    targets = [encode(*truth(json.loads(c["geometry_text"]))) for c in cases[:limit]]
    summary = []
    for kind in ("lengths", "actions", "ports"):
        index = Index(rows, kind)
        for mode, delta in (("aligned", 0), ("shifted", -1)):
            key = kind + "_" + mode
            for i, t in enumerate(targets):
                d = index.support(t, rank[i + delta])
                if not d["atoms"] <= d["splice"] <= d["whole"]:
                    raise ValueError("Invalid support")
                if unseen[i] and kind != "lengths" and d["whole"] <= len(rows):
                    raise ValueError("Novelty mismatch")
                saved[i][key] = d
            for support in ("total", "seen", "unseen"):
                group = [
                    r[key]
                    for r in saved
                    if support == "total" or r["unseen"] == int(support == "unseen")
                ]
                if not group:
                    continue
                for k in sorted({32, min(256, len(rows)), len(rows)}):
                    summary.append(
                        dict(
                            support=support,
                            n=len(group),
                            code=kind,
                            mode=mode,
                            k=k,
                            **{v: sum(t[v] <= k for t in group) for v in group[0]},
                        )
                    )
        del index
    for i, r in enumerate(saved, 1):
        for mode in ("aligned", "shifted"):
            for k in ("whole", "splice", "atoms"):
                a, b, c = [
                    r[m + "_" + mode][k] for m in ("lengths", "actions", "ports")
                ]
                if a > b or b > c or (k != "atoms" and b != c):
                    raise ValueError("Inconsistent representation")
        record_json(out / f"case_{i:03d}.json", r)
    write(out / ("first.csv" if first else "summary.csv"), summary)
    print("complete", limit, len(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "plan", "baseline", "paired", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
