"""Privileged amount assay on repeated programs, after sealing blind predictions."""

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import GATHER_MIN, decode_rule, supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_anonymous import trajectory
from predict_gather_contrast import helpers
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from probe_receiver_context import inspect
from seam_fragments import signature
from train_gather_contrast import HIGH, LOW, MODES, load
from train_inverse_gather import directions
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, features, links

from sewable.gen.train import target_of

ARMS = ("independent", *MODES)
TESTS = (
    ("within", "absolute"),
    ("within", "random"),
    *((m, "independent") for m in MODES),
)
REPS = 10000


@torch.no_grad()
def decode(net, x, tokens, classifier, models):
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (feat, sides), logits, mask = features(h[0], k[0], v[0], tokens, classifier)
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    z = directions(combine(feat, sides, "paired"), edges)
    values = {m: models[m](z).double().clamp(LOW, HIGH).tolist() for m in MODES}
    return values, [decode_rule(l) for l in logits["program"].numpy()]


def observations(obj, old, net, x, classifier, models):
    g, t, _, _, _, order, codes = supervision(obj)
    values, roles = decode(net, x, t, classifier, models)
    prior = old["pred"]["aligned"]
    if roles != prior["roles"] or inspect(g, order, codes, old["pred"]) != old["pairs"]:
        raise ValueError("Role replay mismatch")
    panels = {p["name"]: p for p in g["panels"]}
    key = (bytes(t), tuple(tuple(codes[j][:2]) if codes[j] else () for j in order))
    pairs = []
    for i, (j, (a, b, _)) in enumerate(zip(order, g["stitches"], strict=True)):
        c = codes[j]
        if not c or c[0] != "gather":
            continue
        side = c[1]
        name, edge = (a, b)[side]
        length = float(curve(panels[name], edge).length())
        pred = [
            1 / max(1 + GATHER_MIN, math.exp(prior["independent"][i][side])),
            *[values[m][i][side] for m in MODES],
        ]
        pairs.append(
            {
                "slot": i,
                "d": length,
                "u": 1 / c[2],
                "pred": pred,
                "modal": round(c[2], 5) == 1.1,
                "correct": bool(roles[i] and roles[i][:2] == c[:2]),
            }
        )
    return key, pairs


def paired_counts(units):
    # First column counts seams. Cols 1,2,3 are hits, total absolute error and hits with correct roles.
    z = np.asarray(units, dtype=float)
    if (
        z.ndim != 3
        or z.shape[1:] != (len(ARMS), 4)
        or np.any(z[:, :, 0] <= 0)
        or not np.all(z[:, :, 0] == z[:, 0:1, 0])
    ):
        raise ValueError("Nonpaired clusters")
    denom = z[:, 0, 0].sum()
    totals = z.sum(0)
    point = totals[:, 1:] / denom
    rng = np.random.default_rng(1212)
    pieces = []
    for _ in range(REPS // 100):
        summed = z[rng.integers(len(z), size=(100, len(z)))].sum(1)
        pieces.append(summed[:, :, 1:] / summed[:, :, :1])
    draws = np.concatenate(pieces)
    results = []
    for m, ctrl in TESTS:
        a, b = ARMS.index(m), ARMS.index(ctrl)
        delta = point[a] - point[b]
        lo, hi = np.percentile(draws[:, a] - draws[:, b], [2.5, 97.5], axis=0)
        for j, k in enumerate(("hit_ppm", "error_um", "both_ppm")):
            scale = 1000 if j == 1 else 1000000
            results.append(
                {
                    "method": m,
                    "control": ctrl,
                    "metric": k,
                    "delta": round(scale * delta[j]),
                    "lo": round(scale * lo[j]),
                    "hi": round(scale * hi[j]),
                }
            )
    return totals, results


def counts(pairs):
    errors = np.array([[r["d"] * abs(r["u"] - p) for p in r["pred"]] for r in pairs])
    hit = errors <= 3
    return np.stack(
        [
            np.full(len(ARMS), len(pairs)),
            hit.sum(0),
            errors.sum(0),
            (hit & np.array([r["correct"] for r in pairs])[:, None]).sum(0),
        ],
        axis=1,
    )


def pair_stats(items):
    n = 0
    correct = np.zeros(len(ARMS))
    err = correct.copy()
    scale = correct.copy()
    total = 0.0
    for one, two in combinations(items, 2):
        for a, b in zip(one, two, strict=True):
            if a["slot"] != b["slot"]:
                raise ValueError("Broken slot")
            delta = a["u"] - b["u"]
            # Two nonoverlapping 3 mm intervals necessitate a direction of change.
            if abs(delta) <= 3 / a["d"] + 3 / b["d"]:
                continue
            diff = np.array(a["pred"]) - np.array(b["pred"])
            n += 1
            correct += delta * diff > 0
            total += abs(delta)
            err += abs(delta - diff)
            scale += abs(diff)
    return n, correct, total, err, scale


def summarize(rows, first):
    buckets = defaultdict(list)
    for row in rows:
        if row["pairs"]:
            buckets[row["group"]].append(row["pairs"])
    repeated = [v for v in buckets.values() if len(v) > 1]
    groups = {"all": [[r["pairs"]] for r in rows], "repeat": repeated}
    summary = []
    contrasts = []
    for name, blocks in groups.items():
        for subset in ("all", "other", "modal"):
            units = []
            for chunk in blocks:
                records_ = [
                    r
                    for items in chunk
                    for r in items
                    if subset == "all" or r["modal"] == (subset == "modal")
                ]
                if records_:
                    units.append(counts(records_))
            if not units:
                continue
            total, paired = paired_counts(units)
            meta = {
                "scope": name,
                "subset": subset,
                "clusters": len(units),
                "seams": int(total[0, 0]),
            }
            for m, (n, h, e, b) in zip(ARMS, total, strict=True):
                summary.append(
                    {
                        **meta,
                        "method": m,
                        "hits": int(h),
                        "mae_um": round(1000 * e / n),
                        "both": int(b),
                    }
                )
            contrasts.extend({**meta, **v} for v in paired)
    result = {"summary.csv": summary, "pairs.csv": contrasts}
    if not first:
        prev = {
            (v["scope"], v["subset"]): (v["seams"], v["hits"], v["mae_um"])
            for v in summary
            if v["method"] == "independent"
        }
        if (
            prev["repeat", "all"] != (228, 90, 16671)
            or prev["repeat", "other"] != (164, 30, 22853)
            or prev["all", "other"][0] != 2463
        ):
            raise ValueError("Wrong strata")
        terms = [pair_stats(chunk) for chunk in repeated]
        n, correct, total, err, scale = [sum(v) for v in zip(*terms, strict=True)]
        result["direction.csv"] = [
            {
                "method": m,
                "comparisons": n,
                "correct": int(correct[j]),
                "truth_ppm": round(1e6 * total / n),
                "pred_ppm": round(1e6 * scale[j] / n),
                "mae_ppm": round(1e6 * err[j] / n),
            }
            for j, m in enumerate(ARMS)
        ]
    return result


def run(
    features_path, data, serial, plain, relations, fit, blind, paired, probe, out, first
):
    part = "first" if first else "all"
    n = 8 if first else 500
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    models, tiny = load(fit, cfg, plain, relations, first)
    classifier = heads(relations, plain, cfg)
    bm = read(blind / "protocol.json")
    if (
        bm["helpers"] != helpers()
        or bm["fit"] != digest(fit / "done.json")
        or len(sealed(blind, part)) != n
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Missing blind run")
    pm, pf = inputs(probe, "all", "probe_receiver_context")
    f = paired / "program.val.jsonl"
    if not cfg["paired"] == digest(paired / "paired.json") == pm["paired"] or read(
        paired / "paired.json"
    )["val"]["program"]["sha256"] != digest(f):
        raise ValueError("Wrong split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "small": tiny,
            "fit": bm["fit"],
            "helpers": signature(
                (
                    "probe_receiver_context",
                    "predict_gather_contrast",
                    "train_gather_contrast",
                )
            ),
            "paired": pm["paired"],
            "probe": digest(probe / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "blind": digest(blind / part / "done.json")},
    )
    rows = []
    ids = {}
    files = {}
    for i, v in enumerate(records(f), 1):
        if i > n:
            break
        key, pairs = observations(
            json.loads(target_of(v)),
            checked(probe, pf, i),
            net,
            x[i - 1 : i],
            classifier,
            models,
        )
        row = {
            "source": stamp,
            "rank": i,
            "group": ids.setdefault(key, len(ids)),
            "pairs": pairs,
        }
        path = out / f"case_{i:03d}.json"
        record_json(path, row)
        files[path.name] = digest(path)
        rows.append(row)
    if len(rows) != n:
        raise ValueError("Lost design")
    finish(out, part, files, summarize(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "blind",
        "paired",
        "probe",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
