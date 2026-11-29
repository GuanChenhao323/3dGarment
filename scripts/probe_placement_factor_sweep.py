"""Apply the frozen placement decision across gathering factors on the same native designs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import alignment, program_twins
from probe_program_cap_ambiguity import canonical, declared
from replay_native_gather_edits import topology
from transfer_sleeve_witnesses import cap_edges


def trial(row, data, factor, model):
    plain, pg, pos, gg, neg = program_twins(
        row, data, factor=factor, require_exact=False
    )
    if topology(plain) != topology(pos):
        return {"excluded": "different topology"}
    if canonical(pos, False) != canonical(neg, False):
        return {"excluded": "different flat input"}
    p, g, n = [canonical(v) for v in (plain, pos, neg)]
    e = cap_edges(g)["left", "f"]
    c = declared(pos, gg, e)
    if (
        declared(plain, pg, e)[:1] != ["seam_equal"]
        or not c
        or c[:3] != ["gather", list(e[0]), list(e[1])]
        or abs(c[3] - factor) > 1e-4
    ):
        return {"excluded": "different declaration"}
    old = oriented_lengths(p)[e]
    l, s = oriented_lengths(g)[e]
    if (
        oriented_lengths(n)[e] != (l, s)
        or abs(old[0] - old[1]) > 3
        or abs(l / factor - s) > 3
        or abs(l - s) <= 3
    ):
        return {"excluded": "different decoded residual class"}
    scores = [
        float(
            ((alignment(v) - model["center"]) / model["scale"]) @ model["weights"]
            + model["bias"]
        )
        for v in (g, n)
    ]
    return {
        "scores": scores,
        "positive": int(scores[0] > 0),
        "negative": int(scores[1] > 0),
    }


def run(a):
    model = json.loads((a.placement / "model.json").read_text())
    base = json.loads((a.placement / "test.json").read_text())["rows"]
    if set(base) & set(model["ids"]):
        raise ValueError("Overlapping cohort")
    factors = (1.05, 1.10, 1.20, 1.40, 1.80)
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "model": digest(a.placement / "model.json"),
            "baseline": digest(a.placement / "test.json"),
            "factors": list(factors),
            "cohort": digest(a.cohort / "summary.json"),
        },
    )
    summary = {}
    for factor in factors:
        totals = Counter()
        for gid, dec in base.items():
            f = gid.split("__")[-1] + ".json"
            path = a.out / (str(factor) + "_" + f)
            if not path.exists():
                r = trial(
                    json.loads((a.cohort / f).read_text()), a.dataset, factor, model
                )
                record_json(path, {"id": gid, "result": r})
            j = json.loads(path.read_text())
            if j["id"] != gid:
                raise ValueError("Changed cached ID")
            r = j["result"]
            if factor == 1.2 and [r.get("positive"), r.get("negative")] != dec:
                raise ValueError("Baseline decisions changed")
            if "excluded" in r:
                totals[r["excluded"]] += 1
            else:
                totals["eligible"] += 1
                totals["intentional_gather_correct"] += r["positive"]
                totals["damaged_equal_correct"] += 1 - r["negative"]
                totals["both"] += int(r["positive"] > r["negative"])
        summary[str(factor)] = dict(totals)
    record_json(a.out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("placement", "cohort", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
