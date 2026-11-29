"""Compare placement rules using the same geometric repair and native-target edit on each twin."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from anchor_cap_repairs import anchored
from attribute_repair_support import valid_seams
from compare_visible_repairs import pair
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import program_twins
from probe_program_cap_ambiguity import canonical
from score_repair_geometry import samples
from sewable.gen.schema import constraints_text
from transfer_sleeve_witnesses import cap_edges


def case(row, observed, edit, replay, dataset):
    plain, pg, pos, gg, neg = program_twins(row, dataset)
    raw, _ = decode(neg)
    raw_pos, _ = decode(pos)
    if not np.array_equal(samples(raw), samples(raw_pos)):
        raise ValueError("Raw cuts differ")
    caps = list(cap_edges(canonical(neg)).values())
    keys = {pair(*e) for e in caps}
    cut = anchored(raw, caps, True, True)
    if np.linalg.norm(samples(cut) - samples(raw), axis=1).max() <= 1e-6:
        raise ValueError("Equalizing an intact gather should change the cut")
    truth = []
    for reference, graph in ((pos, gg), (plain, pg)):
        ref, g = decode(reference, constraints_text(reference, graph))
        good = valid_seams(ref, g)[0]
        before = valid_seams(raw, g)[0]
        if not keys.issubset(good):
            raise ValueError("Original intent fails on clean target")
        unchanged = np.linalg.norm(samples(raw) - samples(ref), axis=1) <= 1e-6
        trials = {}
        for keep, pat in ((True, raw), (False, cut)):
            final = valid_seams(pat, g)[0]
            moved = np.linalg.norm(samples(raw) - samples(pat), axis=1)
            trials[keep] = dict(
                recovered=len((keys - before) & final),
                lost=len(before - final),
                harm=int(np.any(moved[unchanged] > 1)),
                untouched=bool(moved.max() < 1e-6),
            )
        truth.append(trials)
    policies = {
        **observed["decisions"],
        "always_keep": [1, 1],
        "always_repair": [0, 0],
        "known_type": [1, 0],
    }
    output = {}
    for policy, (positive, negative) in policies.items():
        a, b = truth[0][bool(positive)], truth[1][bool(negative)]
        repaired = (
            a["untouched"] and b["recovered"] == 4 and not b["lost"] and not b["harm"]
        )
        x, y = (
            edit["histories"][kind]["observed_ratio" if choice else "equal"]
            for kind, choice in (("gather", positive), ("error", negative))
        )
        edited = all(
            r["target_all_3mm"] and not r["other_missing"] and not r["unchanged_moved"]
            for r in (x, y)
        )
        output[policy] = dict(
            repaired=int(repaired),
            edited=int(edited),
            joint=int(repaired and edited),
            recovered=b["recovered"],
            lost=a["lost"] + b["lost"],
            damaged_gathers=int(not a["untouched"]),
        )
    if (
        output["logistic"]["repaired"] != replay["repair"]
        or output["logistic"]["edited"] != replay["edit"]
    ):
        raise ValueError("Archived paired endpoints do not replay")
    return output


def run(a):
    p, e = read(a.decisions), read(a.edits / "protocol.json")
    joint = read(a.edits / "paired_tasks.json")
    if (
        p["cohort"] != digest(a.cohort / "summary.json")
        or p["placement"] != e["decisions"]
        or joint["edits"] != digest(a.edits / "summary.json")
    ):
        raise ValueError("Different cohort or placement decisions")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "decisions": digest(a.decisions),
            "combined": digest(a.edits / "paired_tasks.json"),
        },
    )
    totals = {}
    replay = joint["methods"]["placement"]["cases"]
    for gid in sorted(replay):
        f = gid.split("__")[-1] + ".json"
        path = a.out / f
        if not path.exists():
            res = case(
                read(a.cohort / f),
                p["rows"][gid],
                read(a.edits / f),
                replay[gid],
                a.dataset,
            )
            record_json(path, {"id": gid, "outcomes": res})
        row = read(path)
        if row["id"] != gid:
            raise ValueError("Wrong cached design")
        for k, v in row["outcomes"].items():
            totals.setdefault(k, Counter()).update(v)
    record_json(a.out / "summary.json", {"eligible": len(replay), "outcomes": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("decisions", "edits", "cohort", "dataset", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    run(p.parse_args())
