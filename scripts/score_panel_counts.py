"""Grade sealed blind counts, then intervene with privileged per-panel counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_prefix_addresses import analyze
from audit_stitch_novelty import records
from beam_prefix import load
from decode_panel_counts import BLIND, decode, helpers
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import interval
from train_panel_counts import extract

from sewable.gen.train import target_of

METHODS = ("prefix", *BLIND, "reference")
FIELDS = (
    "valid",
    "panels",
    "stitches",
    "both",
    "degrees",
    "ordered",
    "plan",
    "incidence",
    "oriented",
    "rings",
    "exact",
)
PAIRS = (
    ("predicted", "prefix"),
    ("predicted", "shifted"),
    ("reference", "prefix"),
    ("reference", "predicted"),
)


def score(tokens, target, pred):
    truth = extract(tokens)
    a = pred["actions"]
    plan = extract(a) if a else None
    if (plan is None) != (pred["plan"] is None) or (
        plan is not None and plan != list(map(tuple, pred["plan"]))
    ):
        raise ValueError("Inconsistent counts")
    r = analyze(a, tokens, target)
    r["plan"] = int(plan == truth)
    r["ordered"] = int(
        plan is not None and [v[:2] for v in plan] == [v[:2] for v in truth]
    )
    if not r["plan"] <= r["ordered"] <= r["degrees"]:
        raise ValueError("Non-nested counts")
    return r


def summarize(rows):
    summary = []
    pairs = []
    for name, g in [*groups(rows), ("new_order", [r for r in rows if r["novel"]])]:
        if not g:
            continue
        for m in METHODS:
            summary.append(
                {
                    "support": name,
                    "method": m,
                    "n": len(g),
                    **{k: sum(r[m][k] for r in g) for k in FIELDS},
                }
            )
        for m, b in PAIRS:
            d = np.array([[r[m][k] - r[b][k] for k in FIELDS] for r in g])
            for k, x, ci in zip(FIELDS, d.T, interval(d), strict=True):
                pairs.append(effect(name, m, b, k, x, ci))
    return {"summary.csv": summary, "pairs.csv": pairs}


def run(
    features, data, serial, plain, counts, blind, paired, refs, audit, pred, out, first
):
    part = "first" if first else "all"
    n = 8 if first else 500
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg, old = load(features, data, serial, plain, counts, blind)
    pm = read(pred / "protocol.json")
    am = read(audit / "protocol.json")
    if (
        pm["helpers"] != helpers()
        or pm["prefix"] != digest(blind / "done.json")
        or am["code"] != digest(Path(__file__).with_name("audit_prefix_addresses.py"))
        or not am["paired"]
        == pm["paired"]
        == cfg["paired"]
        == digest(paired / "paired.json")
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Changed inputs")
    pf = sealed(pred, part)
    af = sealed(audit, part)
    predictions = [checked(pred, pf, i + 1) for i in range(n)]
    if not first and any(
        v["predicted"]["plan"] != predictions[(i + 1) % n]["shifted"]["plan"]
        for i, v in enumerate(predictions)
    ):
        raise ValueError("Image shift mismatch")
    baseline = [checked(audit, af, i + 1) for i in range(n)]
    cases = cohort(paired, refs)
    geom = list(records(paired / "geometry.val.jsonl"))
    targets = []
    tokens = []
    for case, ref in zip(geom[:n], cases[:n], strict=True):
        obj = json.loads(target_of(case))
        if any(
            case[k] != ref[k] for k in ("design_id", "garment_id", "images", "split")
        ) or structure(obj) != structure(json.loads(ref["geometry_text"])):
            raise ValueError("Reference mismatch")
        targets.append(structure(obj))
        tokens.append(supervision({**obj, "relations": [0] * len(obj["stitches"])})[1])
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_prefix_addresses",
                    "decode_panel_counts",
                    "beam_prefix",
                    "score_prefix_beam",
                    "train_panel_counts",
                    "score_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "pred": digest(pred / "protocol.json"),
            "audit": digest(audit / "protocol.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "pred": digest(pred / part / "done.json"),
            "audit": digest(audit / part / "done.json"),
        },
    )
    rows = []
    files = {}
    for start in range(0, n, 8):
        oracle = decode(
            net, x[start : start + 8], [extract(t) for t in tokens[start : start + 8]]
        )
        for i, intervention in enumerate(oracle, start):
            t = tokens[i]
            base = baseline[i]
            a = old[i]["actions"] if old[i]["status"] == "ok" else None
            inputs = {
                "prefix": {"actions": a, "plan": extract(a) if a else None},
                **{k: predictions[i][k] for k in BLIND},
                "reference": intervention,
            }
            row = {
                "rank": i + 1,
                "source": stamp,
                "novel": base["novel"],
                "unseen": base["unseen"],
                "intervention": intervention,
                **{k: score(t, targets[i], v) for k, v in inputs.items()},
            }
            if (
                any(row["prefix"][k] != v for k, v in base["prefix"].items())
                or not row["reference"]["plan"]
            ):
                raise ValueError("Replay mismatch")
            for key in BLIND:
                if (
                    row[key]["plan"]
                    and inputs[key]["actions"] != intervention["actions"]
                ):
                    raise ValueError("Same counts must replay")
            f = out / f"case_{i + 1:03d}.json"
            record_json(f, row)
            files[f.name] = digest(f)
            rows.append(row)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "counts",
        "blind",
        "paired",
        "refs",
        "audit",
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
