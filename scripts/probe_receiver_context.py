"""Privileged topology diagnostic. Decode both directions before inspecting any amount."""

import argparse
import json
import math
from pathlib import Path

import torch
from anonymous_pattern import GATHER_MIN, decode_rule, supervision
from audit_stitch_novelty import records
from direct_gather_mode import finish
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import helpers, load
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from seam_fragments import signature
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, features, links

from sewable.gen.train import target_of

VIEWS = ("aligned", "shifted")
METHODS = ("program_fixed", "program", "independent", "shared")


@torch.no_grad()
def decode(tokens, net, x, classifiers, models):
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (feat, sides), logits, mask = features(h[0], k[0], v[0], tokens, classifiers)
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    z = combine(feat, sides, "paired")
    raw = logits["program"]
    out = {
        "roles": [decode_rule(t) for t in raw.numpy()],
        "program": raw[:, 8:10].tolist(),
    }
    for arm, head in models.items():
        _, s, r = head(z, edges, raw, arm == "shared")
        out[arm] = r.tolist()
        out[arm + "_mm"] = (120 * s.exp()).tolist()
    return out


def measure(ref, donor, receiver, r, scale, role):
    if (
        not all(math.isfinite(v) and v > 0 for v in (ref, r, donor, receiver))
        or min(ref, r) <= 1
    ):
        raise ValueError("Invalid gather")
    err = donor * abs(1 / ref - 1 / r)
    return {
        "correct_role": int(role),
        "within": int(err <= 3),
        "both": int(role and err <= 3),
        "error_um": round(err * 1000),
        "reference_um": round(abs(donor / ref - receiver) * 1000),
        "length_um": None if scale is None else round(abs(receiver - scale) * 1000),
    }


def inspect(g, order, codes, outputs):
    panels = {p["name"]: p for p in g["panels"]}
    result = []
    for i, (opener, (a, b, _)) in enumerate(zip(order, g["stitches"], strict=True)):
        c = codes[opener]
        if not c or c[0] != "gather":
            continue
        side = c[1]
        u, v = [
            float(curve(panels[k], j).length())
            for k, j in ((a, b) if side == 0 else (b, a))
        ]
        row = {"index": i, "subset": "modal" if round(c[2], 5) == 1.1 else "other"}
        for view, pred in outputs.items():
            role = pred["roles"][i]
            correct = bool(role and role[:2] == c[:2])
            row[view] = {}
            for m in METHODS:
                r = (
                    1.1
                    if m == "program_fixed"
                    else max(1 + GATHER_MIN, math.exp(pred[m][i][side]))
                )
                scale = pred[m + "_mm"][i][side] if m + "_mm" in pred else None
                row[view][m] = measure(c[2], u, v, r, scale, correct)
        result.append(row)
    return result


def summary(rows):
    # One row per design in the private archive, summaries over stitches only.
    table = []
    for family in ("all", "modal", "other"):
        group = [
            r
            for r in rows
            if any(family == "all" or a["subset"] == family for a in r["pairs"])
        ]
        samples = [
            a
            for r in group
            for a in r["pairs"]
            if family == "all" or a["subset"] == family
        ]
        if not samples:
            continue
        for view in VIEWS:
            for m in METHODS:
                h = [a[view][m] for a in samples]
                table.append(
                    {
                        "subset": family,
                        "view": view,
                        "method": m,
                        "designs": len(group),
                        "gathers": len(h),
                        **{
                            k: sum(r[k] for r in h)
                            for k in ("correct_role", "within", "both")
                        },
                        **{
                            k: round(sum(r[k] for r in h) / len(h))
                            if h[0][k] is not None
                            else ""
                            for k in ("error_um", "length_um", "reference_um")
                        },
                    }
                )
    if not table:
        raise ValueError("Empty probe")
    return table


def run(features_path, data, serial, plain, relations, paired, fit, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    models, small = load(fit, cfg, plain, relations, first)
    classifiers = heads(relations, plain, cfg)
    paths = [paired / (k + ".val.jsonl") for k in ("geometry", "program")]
    meta = read(paired / "paired.json")
    if (
        small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 500
        or digest(paired / "paired.json") != cfg["paired"]
        or any(digest(p) != meta["val"][p.name.split(".")[0]]["sha256"] for p in paths)
    ):
        raise ValueError("Expected full development data")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **helpers(),
                **signature(
                    ("predict_receiver", "probe_mate_length", "audit_stitch_novelty")
                ),
            },
            "fit": digest(fit / "done.json"),
            "paired": cfg["paired"],
            "privileged": "ground_truth_action_sequence_then_donor_scoring",
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    seals = {}
    for i, (a, b) in enumerate(zip(*map(records, paths), strict=True), 1):
        if first and i > 8:
            break
        if a["split"] != "val" or any(
            a[k] != b[k] for k in ("garment_id", "design_id", "split", "images")
        ):
            raise ValueError("Unpaired topology diagnostic")
        f = out / f"case_{i:03d}.json"
        obj = json.loads(target_of(b))
        geometry = json.loads(target_of(a))
        if not f.exists():
            g, tokens, _, _, _, order, codes = supervision(obj)
            neutral = {**geometry, "relations": [0] * len(order)}
            if supervision(neutral)[1] != tokens:
                raise ValueError("Labels changed topology")
            outputs = {
                view: decode(tokens, net, x[j : j + 1], classifiers, models)
                for view, j in zip(VIEWS, ((i - 1) % 500, (i - 2) % 500), strict=True)
            }
            record_json(
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "count": len(order),
                    "pairs": inspect(g, order, codes, outputs),
                    "pred": outputs,
                },
            )
        r = read(f)
        if r["source"] != stamp or r["rank"] != i:
            raise ValueError("Wrong diagnostic cache")
        expected = sum(1 for c in obj["relations"] if c and c[0] == "gather")
        if r["count"] != len(geometry["stitches"]) or len(r["pairs"]) != expected:
            raise ValueError("Missing self-stitch or gather")
        del r["pred"]
        rows.append(r)
        seals[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500) or (
        not first and sum(r["count"] for r in rows) != 14266
    ):
        raise ValueError("Wrong denominator")
    finish(out, "first" if first else "all", seals, {"summary.csv": summary(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "paired",
        "fit",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
