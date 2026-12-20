"""Seal operations on training-only supplied cycles before scoring held-out programs."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from fit_rooted_reader import Sewing, decide
from fit_rooted_reader import fit as rooted_fit
from fit_stitch_address_table import config
from fit_stitch_address_table import fit as named_fit
from fit_stitch_address_table import predict as named_predict
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from probe_mate_length import curve
from score_rule_recovery import agreement
from seam_fragments import signature

from experiments.structure import paired_walk as walk
from sewable.gen.train import target_of

SPEC = Path("docs/paired-traversal.md")
KEYS = ("types", "roles", "full")


def rows(folder, arm, start, end):
    seen = set()
    for i, r in enumerate(islice(records(folder / f"{arm}.train.jsonl"), end), 1):
        if r["split"] != "train" or r["design_id"] in seen:
            raise ValueError("Wrong training identity")
        seen.add(r["design_id"])
        if i <= start:
            continue
        obj = json.loads(target_of(r))
        if (arm == "program") != ("relations" in obj):
            raise ValueError("Unexpected access")
        yield i, r["design_id"], obj
    if len(seen) != end:
        raise ValueError("Missing source rows")


def fingerprint(g):
    return sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()


def predict(paired, n, k):
    def source():
        for _, _, obj in rows(paired, "program", 0, n):
            yield obj

    bank, groups, total = walk.train(source())
    if n == 128:
        refs = rooted_fit(source())[0]
        addr = named_fit(source())[0]
    data = []
    for i, key, g in rows(paired, "geometry", n, n + k):
        v = walk.shell(g)
        r = walk.predict(v, bank, groups)
        if n == 128:
            ctrl = {
                "rooted": [decide(t, refs)[0] for t in Sewing(v).signatures()],
                "named": named_predict(v, addr)[0]["procedure"],
            }
            for m, a in ctrl.items():
                if [t[0] for t in r["policies"][m]] != a:
                    raise ValueError("Baseline disagreement")
        data.append({"rank": i, "id": key, "shell": fingerprint(v), **r})
    return {"joins": total, "groups": len(groups), "rows": data}


def quality(truth, op, length):
    if not truth:
        return 0 if op else 3
    if not op or truth[0] != op[0]:
        return 0
    if truth[1] != op[1]:
        return 1
    a = agreement(
        truth[0], truth[2], length, (op[0], (op[1], 0), None, op[2]), (truth[1], 0)
    )
    return 2 + int(a["three"])


def evaluate(g, r):
    ops = g["relations"]
    panels = {p["name"]: p for p in g["panels"]}
    lengths = []
    for op, (a, b, _) in zip(ops, g["stitches"], strict=True):
        length = 0.0
        if op:
            p, i = (a, b)[1 - op[1]]
            length = float(curve(panels[p], i).length())
        if not math.isfinite(length) or length < 0:
            raise ValueError("Bad receiver")
        lengths.append(length)
    if not ops or set(r["policies"]) != set(walk.METHODS):
        raise ValueError("Empty query")
    scores = {}
    for name, out in r["policies"].items():
        d = Counter()
        for truth, length, (op, j, mask, anymask) in zip(
            ops, lengths, out, strict=True
        ):
            v = quality(truth, op, length)
            for z, m in enumerate(KEYS, 1):
                d["join_" + m] += int(v >= z)
            d["joins"] += 1
            if name in (*walk.CHANNELS, "ends"):
                level = {-2: "tied", -1: "missing", 0: "component", 4: "local"}.get(
                    j, "middle"
                )
                d[level] += 1
                if v < 2:
                    bit = 1 << declaration(truth)[0]
                    if j < 0:
                        issue = level
                    elif mask & bit:
                        issue = "vote"
                    elif anymask & bit:
                        issue = "other_level"
                    else:
                        issue = "unsupported"
                    d["err_" + issue] += 1
        for m in KEYS:
            d[m] = int(d["join_" + m] == d["joins"])
        scores[name] = d
    return {
        "rank": r["rank"],
        "unseen": r["unseen"],
        "group": r["group"],
        "scores": scores,
    }


def decision(index):
    def gain(tag, c, k="roles"):
        return index[tag, "gap"][k] - index[tag, c][k]

    return int(
        min(gain("all", c) for c in ("rooted", "named")) >= 8
        and gain("all", "ends") > 0
        and gain("unseen", "named") >= 3
        and gain("all", "named", "full") >= 0
    )


def tables(data):
    counts = []
    pairs = []
    levels = []
    for tag in ("all", "unseen"):
        g = [r for r in data if tag == "all" or r[tag]]
        for m in walk.METHODS:
            c = Counter()
            for r in g:
                c.update(r["scores"][m])
            info = {"support": tag, "n": len(g), "reader": m}
            keys = (*KEYS, "joins", *["join_" + k for k in KEYS])
            counts.append({**info, **{k: c[k] for k in keys}})
            if m in (*walk.CHANNELS, "ends"):
                scope = ("tied", "missing", "component", "middle", "local")
                issues = (
                    "err_tied",
                    "err_missing",
                    "err_vote",
                    "err_other_level",
                    "err_unsupported",
                )
                if (
                    sum(c[k] for k in scope) != c["joins"]
                    or sum(c[k] for k in issues) != c["joins"] - c["join_roles"]
                ):
                    raise ValueError("Unaccounted error")
                levels.append({**info, **{k: c[k] for k in scope + issues}})
        spec = [(c, k) for c in walk.METHODS if c != "gap" for k in KEYS]
        delta = np.array(
            [[r["scores"]["gap"][k] - r["scores"][m][k] for m, k in spec] for r in g]
        )
        for (m, k), d, ci in zip(
            spec, delta.T, cluster([r["group"] for r in g], delta), strict=True
        ):
            pairs.append(
                {
                    "support": tag,
                    "n": len(g),
                    "control": m,
                    "metric": k,
                    "gain": int((d > 0).sum()),
                    "loss": int((d < 0).sum()),
                    **{p: ci[p] for p in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    index = {(r["support"], r["reader"]): r for r in counts}
    return {
        "pairwalk_counts.csv": counts,
        "pairwalk_pairs.csv": pairs,
        "pairwalk_levels.csv": levels,
        "pairwalk_gate.csv": [{"transfer": decision(index)}],
    }


def run(paired, root, first, published, stage):
    private(root)
    if first and published:
        raise ValueError("No pilot publication")
    n, k = (128, 16) if first else (6400, 1600)
    study = root / "pair_walk"
    study.mkdir(exist_ok=True)
    folder = study / ("pilot" if first else "main")
    folder.mkdir(exist_ok=True)
    inputs = config(paired)
    geo = digest(paired / "geometry.train.jsonl")
    if geo != read(paired / "paired.json")["train"]["geometry"]["sha256"]:
        raise ValueError("Unverified inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "reader": digest(Path(walk.__file__)),
        "plan": digest(SPEC),
        "program": inputs,
        "geometry": geo,
        "n": n,
        "k": k,
        "helpers": signature(
            (
                "fit_stitch_address_table",
                "fit_rooted_reader",
                "stitch_topology",
                "score_rule_recovery",
                "cluster_plan_rules",
                "direct_gather_mode",
                "prepare_anonymous",
                "probe_mate_length",
            )
        ),
    }
    if not first:
        p = study / "pilot"
        if read(p / "protocol.json") != {**stamp, "n": 128, "k": 16}:
            raise ValueError("Pilot source")
        check(p, "all")
    if stage == "predict" and not published:
        record_json(folder / "protocol.json", stamp)
    elif read(folder / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    path = folder / "prediction.json"
    if stage == "predict":
        r = predict(paired, n, k)
        if published:
            check(folder, "blind")
            if read(path) != r:
                raise ValueError("Prediction drift")
        else:
            record_json(path, r)
            finish(folder, "blind", {path.name: digest(path)})
        print(
            "training",
            n,
            r["joins"],
            r["groups"],
            "queries",
            len(r["rows"]),
            digest(folder / "blind/done.json"),
            flush=True,
        )
        return
    check(folder, "blind")
    if published:
        check(folder, "all")
    pred = read(path)["rows"]
    scored = []
    for row, (i, key, g) in zip(pred, rows(paired, "program", n, n + k), strict=True):
        if (
            i != row["rank"]
            or key != row["id"]
            or fingerprint(walk.shell(g)) != row["shell"]
        ):
            raise ValueError("Different target")
        scored.append(evaluate(g, row))
    metrics = {} if first else tables(scored)
    dst = folder / "outcomes.json"
    if published:
        if read(dst) != scored:
            raise ValueError("Replay outcomes")
    else:
        record_json(dst, scored)
        finish(
            folder,
            "all",
            {
                dst.name: digest(dst),
                "blind/done.json": digest(folder / "blind/done.json"),
            },
            metrics,
        )
    for name, vals in metrics.items():
        src = folder / "all" / name
        if src.read_bytes() != render(vals) or (
            published and Path("reports", name).read_bytes() != render(vals)
        ):
            raise ValueError("Report mismatch")
        print(name, digest(src))
    print("score", digest(folder / "all/done.json"), flush=True)


def check(folder, phase):
    a = read(folder / phase / "done.json")
    if a["source"] != digest(folder / "protocol.json") or any(
        digest(folder / f) != h for f, h in a["files"].items()
    ):
        raise ValueError("Stale receipt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("predict", "grade"))
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
