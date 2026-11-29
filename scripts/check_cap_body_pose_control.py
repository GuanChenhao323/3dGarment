"""Evaluate the frozen avatar pose rule on matched drafts and transfer its decisions into CAD."""

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import yaml
from edit_matched_cap_intents import trial as edit_trial
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import alignment, program_twins
from probe_program_cap_ambiguity import canonical
from render_cap_action_queries import read
from test_sleeve_span_edits import trial as span_trial


def angle(a, row):
    batch, body, sid = row["id"].split("__")
    f = a.dataset / batch / body / sid / (sid + "_body_measurements.yaml")
    if digest(f) != row["inputs"][1]:
        raise ValueError("Different body measurements")
    return float(yaml.safe_load(f.read_text())["body"]["arm_pose_angle"])


def case(a, record, shuffled, rules, model):
    gid = record["id"]
    results = {}
    for name, body in record["bodies"].items():
        row = body["row"]
        twins = program_twins(row, a.dataset)
        d = np.linalg.norm(
            [alignment(canonical(p)) for p in (twins[2], twins[4])], axis=1
        )
        actual = angle(a, row)
        decisions = {**body["decisions"], "oracle": [1, 0]}
        if (d <= rules["cut_mm"]["distance"]).astype(int).tolist() != decisions[
            "distance"
        ]:
            raise ValueError("Original scalar decisions changed")
        for m, gap in (
            ("pose", abs(10 + actual)),
            ("shuffled", abs(10 + shuffled[name])),
            ("fixed", rules["median_train_gap_mm"]),
        ):
            threshold = rules["cut_mm"]["median_gap" if m == "fixed" else "pose_gap"]
            decisions[m] = (np.abs(d - gap) <= threshold).astype(int).tolist()
        if name == "default_body":
            stored = read(a.cad / (gid.split("__")[-1] + ".json"))
            if stored["id"] != gid:
                raise ValueError("Different default-body outcomes")
            outcomes = stored["binary_actions"]
        else:
            observation = edit_trial(row, model, decisions["logistic"], a.dataset)
            pairs = list(product((0, 1), repeat=2))
            results_by_policy = span_trial(
                row,
                observation,
                decisions,
                a.dataset,
                {f"pair{x}{y}": [x, y] for x, y in pairs},
                chain=True,
            )
            outcomes = {
                f"{x}{y}": results_by_policy[f"pair{x}{y}/guarded_chain"]
                for x, y in pairs
            }
        selected = {k: outcomes["".join(map(str, v))] for k, v in decisions.items()}
        if any(selected[k] != v for k, v in body["outcomes"].items()):
            raise ValueError("Original CAD endpoints changed")
        results[name] = {
            "angle": actual,
            "shuffled_angle": shuffled[name],
            "distances_mm": d.tolist(),
            "decisions": decisions,
            "selected": selected,
            "binary_actions": outcomes,
        }
    return {"id": gid, "bodies": results}


def run(a):
    control = read(a.paired / "summary.json")
    rules = read(a.rules / "protocol.json")
    if rules["training_model"] != digest(a.model) or read(a.paired / "protocol.json")[
        "rules"
    ] != digest(a.rules / "protocol.json"):
        raise ValueError("Different frozen pose threshold")
    records = [read(f) for f in a.paired.glob("rand_*.json")]
    records = sorted(
        (
            r
            for r in records
            if "bodies" in r and all(not v["excluded"] for v in r["bodies"].values())
        ),
        key=lambda r: hashlib.sha256(r["id"].encode()).digest(),
    )
    if len(records) != control["eligible_both"]:
        raise ValueError("Different paired-body denominator")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "paired": digest(a.paired / "summary.json"),
            "rules": digest(a.rules / "protocol.json"),
            "cad": digest(a.cad / "summary.json"),
            "ids": [r["id"] for r in records],
            "permutation": "rotate eligible donor hash order forward by one",
        },
    )
    model = read(a.model)
    counts = {}
    for i, r in enumerate(records):
        gid = r["id"]
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            shuffled = {
                name: angle(a, v["row"]) for name, v in records[i - 1]["bodies"].items()
            }
            record_json(f, case(a, r, shuffled, rules, model))
        c = read(f)
        if c["id"] != gid:
            raise ValueError("Different stored body pair")
        for name, values in c["bodies"].items():
            for method, actions in values["decisions"].items():
                s = counts.setdefault(name, {}).setdefault(
                    method, {"gather": 0, "plain": 0, "intent": 0, "cad": 0}
                )
                s["gather"] += actions[0] == 1
                s["plain"] += actions[1] == 0
                s["intent"] += actions == [1, 0]
                s["cad"] += values["selected"][method]["joint"]
    record_json(a.out / "summary.json", {"eligible": len(records), "groups": counts})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "rules", "cad", "model", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
