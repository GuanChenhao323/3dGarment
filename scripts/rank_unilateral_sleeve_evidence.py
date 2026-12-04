"""Compare both sleeve scores when exactly one gathered side is known to exist."""

import argparse
import json
from pathlib import Path

import torch
from audit_frozen_native_side_intents import ARMS, SIDES, measure, samples
from edit_matched_cap_intents import read
from learn_panel_seam_context import encode
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table
from transfer_sleeve_witnesses import cap_edges, held_out_models


def ranking(geom, nets):
    roles = cap_edges(geom)
    matched = {}
    for i, stitch in enumerate(geom["stitches"]):
        a, b = map(tuple, stitch[:2])
        for key, (sleeve, torso) in roles.items():
            if (a, b) == (sleeve, torso) or (a, b) == (torso, sleeve):
                if key in matched:
                    raise ValueError("Ambiguous cap join")
                matched[key] = i, (1 if a == sleeve else 2)
    if len(matched) != 4:
        raise ValueError("Incomplete cap interfaces")
    yield "relative_ruler", [measure(geom, s, roles)[1] for s in SIDES]
    with torch.no_grad():
        vec = encode(geom)
        for name, net in nets.items():
            logits, _ = net(vec)
            scores = []
            for side in SIDES:
                val = 0.0
                for h in ("f", "b"):
                    i, idx = matched[side, h]
                    val += float(
                        torch.logsumexp(logits[i, [idx, idx + 2]], 0) - logits[i, 0]
                    )
                scores.append(val)
            yield "relative_" + name, scores


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    p = read(a.edits / "protocol.json")
    clean, src = samples(a.validation / "clean")
    if (
        p["records"] != digest(a.edits / "queries.jsonl")
        or clean["adapter_sha256"] != p["adapter_sha256"]
    ):
        raise ValueError("Different evaluation inputs")
    cases = p["cases"]
    order = {n: gid for n, gid in enumerate(src, 1) if f"r{n:03}_left" in cases}
    models = held_out_models(
        a.weights, a.train, {src[gid][0]["design_id"] for gid in order.values()}
    )
    record_json(
        a.out / "protocol.json",
        {
            "edits": digest(a.edits / "protocol.json"),
            "code": digest(Path(__file__)),
            "nets": {m: digest(a.weights / (m + ".pt")) for m in models},
            "tie": "right",
            "reference": "exactly one gathered sleeve",
        },
    )
    bank = {
        (int(r["rank"]), r["damage"], r["mask"]): r
        for r in table(a.edits / "damage_action_bank.csv")
    }
    arms = []

    def decide(row):
        for method, (left, right) in ranking(json.loads(row["geometry_text"]), models):
            yield {
                "method": method,
                "selected": "10" if left > right else "01",
                "tie": int(left == right),
                "margin": left - right,
            }

    for arm in ARMS:
        records = src if arm == "clean" else samples(a.validation / arm)[1]
        for n, gid in order.items():
            truth = cases[f"r{n:03}_left"]["source"]
            for v in decide(records[gid][0]):
                arms.append(
                    dict(
                        rank=n,
                        arm=arm,
                        source=truth,
                        correct=int(v["selected"] == truth),
                        **v,
                    )
                )
    atomic_table(a.out / "arms.csv", arms)
    localized = []
    for line in (a.edits / "queries.jsonl").read_text().splitlines():
        row = json.loads(line)
        c = cases[row["id"]]
        if not c["available"]:
            raise ValueError("Unexpected unavailable registered input")
        n, s, truth = c["rank"], c["side"], c["source"]
        for v in decide(row):
            action = bank[n, s, v["selected"]]
            localized.append(
                dict(
                    rank=n,
                    damaged_side=s,
                    source=truth,
                    correct=int(v["selected"] == truth),
                    joint=int(action["joint"]),
                    **v,
                )
            )
    if len(localized) != 3 * len(cases):
        raise ValueError("Incomplete localized study")
    atomic_table(a.out / "scores.csv", localized)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "edits", "weights", "train", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
