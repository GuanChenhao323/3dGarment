"""Replace only the predicted receiver lengths in a frozen probability decoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from decode_shared_amounts import GRID, K, decide, directed, masses, pattern
from direct_gather_mode import finish
from draw_port_stream import checked
from learn_gather_bindings import resolve
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from train_pair_readout import backbone
from train_signed_feed import decode, load

from sewable.gen.stitch_program import compact


def rank_support(q, length, t):
    allowed = np.abs(GRID - t) * length / t <= 3
    if not allowed.any():
        return 0
    return 1 + int((q > q[allowed].max() + 1e-12).sum())


@torch.no_grad()
def check(ref, d, g, pred, s, ctx):
    e = d["entry"]
    if e["status"] != "ok":
        return []
    net, x, cls, head = ctx
    i = d["rank"]
    out = head(directed(net, x[i - 1 : i], d["beam"][d["pick"]]["actions"], cls))
    probs = out[1].double().softmax(2).numpy()
    old = e["rules"]["learned"]
    if decode(out)[0] != old:
        raise ValueError("New decoder input")
    gt = expected(*reference(ref))
    free = e["drafts"]["free"]
    p = pattern(free)
    links = g["proof"][e["owners"]["learned"]]["initial"]["correspondence"]
    laws = []
    lengths = []
    oracle = []
    items = []
    for j, (edge, a, t) in enumerate(
        zip(free["geometry"]["stitches"], links, old, strict=True)
    ):
        if not t:
            continue
        lengths.append(p.edge(tuple(edge[1 - t[1]])).length())
        oracle.append(lengths[-1])
        laws.append(probs[j, t[1]])
        if a["source"] != "gt_match":
            continue
        u, z = a["gt"]
        k, donor, r, l = gt[pair(u, z)]
        if k != "gather" or tuple(a["gt"][t[1]]) != donor:
            continue
        oracle[-1] = l
        items.append((len(laws) - 1, j, r, l))
    prob = np.asarray(laws).reshape(-1, K)
    plans = pred["plans"]
    if decide(old, plans["median"], prob, np.asarray(lengths), i) != plans:
        raise ValueError("Changed generated decision")
    revised = decide(old, plans["median"], prob, np.asarray(oracle), i)
    mass = masses(prob, np.asarray(oracle))
    result = []
    for k, j, r, l in items:
        row = {
            "nonmodal": int(abs(r - 1.1) > 1e-6),
            "length_error_um": round(abs(lengths[k] - l) * 1000),
            "order": rank_support(mass[k], l, r),
            "peak_ppm": round(float(max(mass[k])) * 1e6),
        }
        for m in ("original", "joint", "single"):
            val = resolve(plans[m])[j][2]
            y = resolve(revised[m])[j][2]
            row[m] = int(abs(val - r) * l / r <= 3)
            row[m + "_known"] = int(abs(y - r) * l / r <= 3)
            row[m + "_changed"] = int(y != val)
        if row["single_known"] and row["order"] != 1:
            raise ValueError("Inconsistent best candidate")
        result.append(row)
    for m in ("original", "joint", "single"):
        if sum(x[m] for x in result) != s["result"][m]["correct"]:
            raise ValueError("Mismatch")
    return result


def tables(rows):
    table = []
    for t in ("all", "seen", "unseen", "nonmodal", "modal"):
        seq = [
            x
            for r in rows
            for x in r["items"]
            if t in ("all", r["support"], "nonmodal" if x["nonmodal"] else "modal")
        ]
        if not seq:
            continue
        n = len(seq)
        for m in ("single", "joint"):
            table.append(
                {
                    "support": t,
                    "method": m,
                    "n": n,
                    "original": sum(x["original"] for x in seq),
                    "correct": sum(x[m] for x in seq),
                    "known": sum(x[m + "_known"] for x in seq),
                    "changed": sum(x[m + "_changed"] for x in seq),
                    "won": sum(x[m + "_known"] > x[m] for x in seq),
                    "lost": sum(x[m + "_known"] < x[m] for x in seq),
                    "rescued": sum(
                        x["original"] and not x[m] and x[m + "_known"] for x in seq
                    ),
                    "incompatible": sum(x["order"] == 0 for x in seq),
                    "best": sum(x["order"] == 1 for x in seq),
                    "five": sum(1 <= x["order"] <= 5 for x in seq),
                    "ten": sum(1 <= x["order"] <= 10 for x in seq),
                    "peak_ppm": round(sum(x["peak_ppm"] for x in seq) / n),
                    "length_error_um": round(
                        sum(x["length_error_um"] for x in seq) / n
                    ),
                }
            )
    return {"scores.csv": table}


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    models,
    paired,
    refs,
    draw,
    grade,
    pred,
    scored,
    out,
    first,
):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    ctx = (
        net,
        x,
        heads(relations, plain, cfg),
        load(models, cfg, plain, relations)["separate"],
    )
    dm, df = inputs(draw, "all", "draw_role_amount")
    gm, gf = inputs(grade, "all", "grade_role_amount")
    pm, pf = inputs(pred, "all", "decode_shared_amounts")
    sm, sf = inputs(scored, "all", "score_shared_amounts")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not cfg["pilot"]
        and cfg["paired"] == dm["paired"] == digest(paired / "paired.json")
        and sm["refs"] == gm["refs"] == digest(refs)
        and sm["grade"] == digest(grade / "all/done.json")
        and sm["pred"] == digest(pred / "all/done.json")
        and pm["draw"] == gm["source"] == digest(draw / "all/done.json")
        and pm["weights"]
        == [digest(z / "done.json") for z in (plain, relations, fit, weights, models)]
    ):
        raise ValueError("Study mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "decode_shared_amounts",
                    "score_shared_amounts",
                    "train_signed_feed",
                    "train_pair_readout",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "score_stitch_program",
                    "draw_port_stream",
                )
            ),
            "source": digest(scored / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_receiver_mass")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot, i)
        else:
            d, g, p, s = (
                checked(draw, df, i),
                checked(grade, gf, i),
                checked(pred, pf, i),
                checked(scored, sf, i),
            )
            if not (
                df[name] == p["input"] == g["input"] and ref["design_id"] == g["design"]
            ):
                raise ValueError("Pairing changed")
            row = {
                "rank": i,
                "source": stamp,
                "support": g["support"],
                "items": check(ref, d, g, p, s, ctx),
            }
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "weights",
        "models",
        "paired",
        "refs",
        "draw",
        "grade",
        "pred",
        "scored",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
