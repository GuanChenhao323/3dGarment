"""Compare full distributions and point decisions at supplied directed gathers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_spatial_candidates import boot
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_spatial_ratio import (
    context,
    load_cells,
)
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_inverse_gather import GRID, choose
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.train import target_of

ARMS = ("common", "common_shift", "local", "local_shift")
DECISIONS = ("window", "median", "mean")
KEYS = ("crps_um", "mass_ppm", *(f"{m}_{k}" for m in DECISIONS for k in ("hit", "um")))


def evaluate(prob, donor, truth):
    choices = choose(prob, donor)
    p = np.asarray(prob, float)
    p = p / p.sum()
    choices["mean"] = 1 / float(p @ GRID)
    y = 1 / float(truth)
    # E|X-y| - E|X-X'|/2 on an ordered discrete grid, converted to mm.
    f = p.cumsum()[:-1]
    distance = donor * (p @ np.abs(GRID - y) - np.diff(GRID) @ (f * (1 - f)))
    if distance < -1e-7:
        raise ValueError("Negative score")
    win = 1 / choices["window"]
    mass = p[np.abs(GRID - win) * donor <= 3 + 1e-9].sum()
    row = {"crps_um": round(distance * 1000), "mass_ppm": round(mass * 1e6)}
    for m in DECISIONS:
        err = donor * abs(1 / choices[m] - y)
        row[m + "_hit"] = int(err <= 3)
        row[m + "_um"] = round(err * 1000)
    return row, choices["window"]


def summarize(rows):
    values = []
    contrasts = []
    for s in ("modal", "other", "all"):
        part = [
            [x for x in r["requests"] if s == "all" or x["subset"] == s] for r in rows
        ]
        n = np.asarray(list(map(len, part)))
        if not n.sum():
            continue
        v = {}
        for m in ARMS:
            z = np.asarray(
                [[sum(x[m][k] for x in d) for k in KEYS] for d in part], float
            )
            v[m] = z
            item = {
                "n": len(rows),
                "method": m,
                "subset": s,
                "requests": int(n.sum()),
                "cases": int(sum(n > 0)),
            }
            for j, k in enumerate(KEYS):
                item[k] = (
                    int(z[:, j].sum())
                    if k.endswith("_hit")
                    else round(float(z[:, j].sum() / n.sum()))
                )
            for k in DECISIONS:
                item[k + "_all"] = sum(
                    int(bool(d) and all(x[m][k + "_hit"] for x in d)) for d in part
                )
            values.append(item)
        if len(rows) != 111:
            continue
        for m, b in (
            ("common", "common_shift"),
            ("local", "local_shift"),
            ("local", "common"),
        ):
            delta = v[m] - v[b]
            for j, k in enumerate(KEYS):
                if k.endswith("_hit"):
                    delta[:, j] *= 1e6
            # Conditional seam metrics resample only contributing design clusters.
            keep = n > 0
            for key, ci in zip(KEYS, boot(n[keep], delta[keep]), strict=True):
                contrasts.append(
                    {
                        "n": len(rows),
                        "method": m,
                        "control": b,
                        "subset": s,
                        "metric": key,
                        **dict(
                            zip(
                                ("delta", "lo", "hi"),
                                [round(float(t)) for t in ci],
                                strict=True,
                            )
                        ),
                    }
                )
    return {"summary.csv": values, **({"paired.csv": contrasts} if contrasts else {})}


@torch.no_grad()
def run(
    feature,
    data,
    serial,
    plain,
    relations,
    receiver,
    folder,
    paired,
    given,
    check,
    cells,
    fit,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(feature, data, serial, plain, "val")
    variants, small = load(folder, cfg, plain, relations, receiver)
    models = heads(relations, plain, cfg)
    gm, gf = inputs(given, "all", "replay_unseen_actions")
    cm, cf = inputs(check, "all", "check_spatial_ratio")
    amount, c, short, roster = load_cells(
        feature, cells, cfg, fit, plain, relations, False
    )
    src = paired / "program.val.jsonl"
    if (
        short
        or small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or cm["fit"] != digest(fit / "done.json")
        or gm["program"] != digest(src)
        or roster != cm["val"]
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **cm["helpers"],
                **signature(("check_spatial_ratio", "audit_spatial_candidates")),
            },
            "inputs": [digest(d / "all/done.json") for d in (check, given)],
            "vectors": digest(folder / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, row in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in cf:
            continue
        g = checked(given, gf, i)
        a = checked(check, cf, i)
        _, t, _, _, _, order, labels = supervision(json.loads(target_of(row)))
        truth = [labels[j] for j in order]
        if [p if p and p[0] == "gather" else 0 for p in truth] != a["plans"][
            "declared"
        ]:
            raise ValueError("Label mismatch")
        req = [v for v in a["requests"] if v["given"]]
        index = {r["index"]: r for r in req}
        where = [(j, p[1]) for j, p in enumerate(a["plans"]["declared"]) if p]
        if set(index) != {j for j, d in where}:
            raise ValueError("Addresses")
        result = {"rank": i, "source": stamp, "input": cf[f.name], "requests": []}
        if where:
            image = x[i - 1 : i]
            entry = g["entry"]
            pred = entry["rules"]["independent"]
            z = proposals(net, image, t, variants, models, entry["drawing"], pred)[
                "free"
            ]
            (pairs, mean), _ = context(net, image, t, models)
            endpoint = torch.stack([pairs[j, d] for j, d in where])
            for j, d in where:
                result["requests"].append({"index": j, "subset": index[j]["subset"]})
            for m in ARMS:
                key = m.split("_")[0]
                cell = c[(i - 1 - int(m.endswith("_shift"))) % len(c)][None]
                prob = amount[key](
                    endpoint,
                    mean[None],
                    cell,
                    torch.zeros(len(where), dtype=torch.long),
                    key,
                ).softmax(1)
                for k, (j, d) in enumerate(where):
                    q, r = evaluate(prob[k].numpy(), z["before"][j][d], truth[j][2])
                    if m != "common_shift":
                        old = "given_" + ("shift" if m == "local_shift" else m)
                        ref = index[j][old]
                        if (
                            abs(r - a["plans"][old][j][2]) > 1e-7
                            or q["window_um"] != ref["error_um"]
                            or q["window_hit"] != ref["hit"]
                        ):
                            raise ValueError("Window mismatch")
                    result["requests"][k][m] = q
        record_json(f, result)
        files[f.name] = digest(f)
        rows.append(result)
        if first and len(rows) == 8:
            break
    if len(rows) != (8 if first else 111):
        raise ValueError("Wrong count")
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "feature",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "folder",
        "paired",
        "given",
        "check",
        "cells",
        "fit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
