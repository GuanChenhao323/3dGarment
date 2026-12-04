"""Read real left/right sleeve intentions from published parameters and score frozen controls."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from edit_matched_cap_intents import read
from grade_frozen_sleeve_profiles import decode
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from run_chunked_validation import verified_predictions
from test_shared_sleeve_reach_families import save
from transfer_sleeve_witnesses import cap_edges

ARMS = ("clean", "pert", "sparse")
SIDES = ("left", "right")


def samples(folder):
    config = read(folder / "batch_protocol.json")
    path = Path(config["records"])
    if digest(path) != config["records_sha256"] or len(config["ids"]) != 500:
        raise ValueError("Unregistered validation prompts")
    predictions = {
        r["id"]: r for r in verified_predictions(folder / "raw.jsonl", config["ids"])
    }
    records = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r["id"] not in predictions:
                continue
            if (
                r["garment_id"] in records
                or r["compact_mirror"]
                or r["task"] != "geo2con"
            ):
                raise ValueError("Expected unique native full-geometry prompts")
            pred = predictions[r["id"]]
            if pred["garment_id"] != r["garment_id"]:
                raise ValueError("Prediction garment mismatch")
            records[r["garment_id"]] = (r, pred["text"])
    if len(records) != 500:
        raise ValueError("Incomplete records")
    return config, records


def measure(g, side, roles):
    lens = oriented_lengths(g)
    target = {roles[side, k][1][0] for k in ("f", "b")}
    sleeves = {roles[side, k][0][0] for k in ("f", "b")}
    segments = [
        (a, b) for (s, t), (a, b) in lens.items() if s[0] in sleeves and t[0] in target
    ]
    ticks = sum(
        math.floor(10 * a + 0.5) - math.floor(10 * b + 0.5) for a, b in segments
    )
    return int(ticks > 1), ticks / 20


def interpret(g, raw, side, roles, upper):
    lens = oriented_lengths(g)
    edges = {
        k: {"sleeve": list(roles[side, k][0]), "torso": list(roles[side, k][1])}
        for k in ("f", "b")
    }
    weights = [lens[roles[side, k]][1] for k in ("f", "b")]
    ops, interval = decode(raw, edges, weights, upper)
    flag = None
    if interval and ops == ["seam_equal", "seam_equal"]:
        flag = 0
    elif interval and all(x in ("ease", "gather") for x in ops) and interval[1] > 1:
        flag = 1
    return flag, "+".join(ops)


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    frozen = read(a.reference / "pred/batch_protocol.json")
    records = {}
    inputs = {}
    for arm in ARMS:
        folder = a.validation / arm
        config, records[arm] = samples(folder)
        if any(
            config[k] != frozen[k]
            for k in (
                "revision",
                "adapter_sha256",
                "adapter_config_sha256",
                "config_sha256",
            )
        ):
            raise ValueError("Model changed")
        inputs[arm] = {
            "protocol": digest(folder / "batch_protocol.json"),
            "predictions": digest(folder / "raw.jsonl"),
        }
    ids = list(records["clean"])
    if any(set(records[k]) != set(ids) for k in ARMS):
        raise ValueError("Unpaired validation arms")
    eligible = []
    for i, gid in enumerate(ids, 1):
        geom = json.loads(records["clean"][gid][0]["geometry_text"])
        if len(cap_edges(geom)) == 4:
            eligible.append((i, gid))
    wanted = {gid.split("__")[-1] for _, gid in eligible}
    exposed = set()
    sha = hashlib.sha256()
    n = 0
    with a.train.open("rb") as stream:
        for line in stream:
            sha.update(line)
            n += 1
            sid = json.loads(line)["garment_id"].split("__")[-1]
            if sid in wanted:
                exposed.add(sid)
    if sha.hexdigest() != read(a.reference / "protocol.json")["training"]:
        raise ValueError("Changed training corpus")
    rows = []
    sources = {}
    for idx, gid in eligible:
        folder = a.dataset.joinpath(*gid.split("__"))
        cfg = folder / (folder.name + "_design_params.yaml")
        sources[gid] = digest(cfg)
        d = load_yaml(cfg)["design"]
        asym = d["left"]["enable_asym"]["v"]
        values = {
            s: float(
                (d["left"] if s == "left" and asym else d)["sleeve"]["connect_ruffle"][
                    "v"
                ]
            )
            for s in SIDES
        }
        if min(values.values()) < 1:
            raise ValueError(
                "An unexpected compression parameter requires separate interpretation"
            )
        truth = {s: int(values[s] > 1) for s in SIDES}
        clean = records["clean"][gid][0]
        for arm in ARMS:
            row, raw = records[arm][gid]
            if row["images"] != clean["images"]:
                raise ValueError("Different source image between arms")
            geom = json.loads(row["geometry_text"])
            roles = cap_edges(geom)
            if len(roles) != 4:
                raise ValueError("Different sleeve interfaces")
            pred, types, ops, tape = {}, {}, {}, {}
            for s in SIDES:
                pred[s], ops[s] = interpret(geom, raw, s, roles, 1.20)
                types[s], _ = interpret(geom, raw, s, roles, float("inf"))
                tape[s], _ = measure(geom, s, roles)
            for method, flags in (
                ("frozen_v2", pred),
                ("operator_only", types),
                ("copy_right_operator", dict.fromkeys(SIDES, types["right"])),
                ("paper_ruler", tape),
                ("copy_right_model", dict.fromkeys(SIDES, pred["right"])),
                ("copy_right_ruler", dict.fromkeys(SIDES, tape["right"])),
            ):
                rows.append(
                    {
                        "rank": idx,
                        "arm": arm,
                        "method": method,
                        "trained": int(folder.name in exposed),
                        "asymmetric_program": int(asym),
                        "different_class": int(truth["left"] != truth["right"]),
                        "different_amount": int(values["left"] != values["right"]),
                        "registered_range": int(max(values.values()) <= 1.2),
                        "left_source_q": values["left"],
                        "right_source_q": values["right"],
                        "left_source": truth["left"],
                        "right_source": truth["right"],
                        "left_flag": flags["left"],
                        "right_flag": flags["right"],
                        "left_ops": ops["left"] if method == "frozen_v2" else "",
                        "right_ops": ops["right"] if method == "frozen_v2" else "",
                        "both": int(flags == truth),
                        "abstained": int(None in flags.values()),
                    }
                )
    record_json(
        a.out / "protocol.json",
        {
            "arms": inputs,
            "source_digests": sources,
            "script": digest(Path(__file__)),
            "train": sha.hexdigest(),
            "training_rows": n,
            "designs": len(ids),
            "eligible": len(eligible),
            "different_suffixes": len(wanted),
        },
    )
    save(a.out / "scores.csv", rows)
    summary = []
    for subset, keep in (
        ("all", lambda r: True),
        ("unseen", lambda r: not r["trained"]),
        ("asymmetric_program", lambda r: r["asymmetric_program"]),
        ("different_class", lambda r: r["different_class"]),
        ("different_amount", lambda r: r["different_amount"]),
        ("registered_range", lambda r: r["registered_range"]),
        ("unseen_different_class", lambda r: r["different_class"] and not r["trained"]),
    ):
        for arm in ARMS:
            for m in (
                "frozen_v2",
                "operator_only",
                "copy_right_operator",
                "paper_ruler",
                "copy_right_model",
                "copy_right_ruler",
            ):
                g = [
                    r for r in rows if keep(r) and r["arm"] == arm and r["method"] == m
                ]
                summary.append(
                    {
                        "subset": subset,
                        "arm": arm,
                        "method": m,
                        "designs": len(g),
                        "both": sum(r["both"] for r in g),
                        "abstained": sum(r["abstained"] for r in g),
                        "plain_called_gather": sum(
                            r[s + "_source"] == 0 and r[s + "_flag"] == 1
                            for r in g
                            for s in SIDES
                        ),
                        "gather_called_plain": sum(
                            r[s + "_source"] == 1 and r[s + "_flag"] == 0
                            for r in g
                            for s in SIDES
                        ),
                    }
                )
    save(a.out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("validation", "reference", "dataset", "train", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
