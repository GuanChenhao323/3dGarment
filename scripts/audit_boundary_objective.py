"""Bound what wider mask pools can recover with fixed conditional scores.

Compare the named reference assignment with the stored feasible solution.
A strict loss rules out recovery of that named assignment by adding columns.
It does not rule out cyclic equivalence after relabeling edges or panels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from condition_image_pairs import active_masks
from decode_image_incidence import Decoder
from diagnose_image_inventory import assess
from fit_image_incidence import factors
from joint_boundary_partners import History, pool
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure
from summarize_visual_archive import rows
from summarize_visual_mates import write

from sewable.gen.train import target_of

EPS = 2e-5


def objective(keys, lut, decoder, history, p):
    ids = [lut[k] for k in keys]
    if len(set(ids)) != len(ids) or (decoder.matrix[:, ids].sum(axis=1) != 0).any():
        raise ValueError("Assignment is infeasible")
    mask = {k[1]: lut[k] for k in keys if k[0] == "mask"}
    names = [k[1] for k in keys if k[0] == "name"]
    if set(names) != set(mask) or len(mask) != sum(k[0] == "mask" for k in keys):
        raise ValueError("Expected a single mask per active name")
    s = decoder.scores(p)
    links = 0.0
    for k in keys:
        if k[0] == "seam":
            j = lut[k]
            links += decoder.weights[j] * history.posterior(
                mask[k[1]], mask[k[3]], j, p[j]
            )
    return np.array(
        [
            sum(float(s[decoder.names[x]]) for x in names),
            sum(float(s[j]) for j in mask.values()),
            links,
        ]
    )


def classify(delta, inside, same):
    total = float(sum(delta))
    if (inside and total > EPS) or (same and np.max(np.abs(delta)) > EPS):
        raise ValueError("Reference contradicts saved optimum")
    return {
        "identical": int(same),
        "higher": int(total > EPS),
        "tied": int(not same and abs(total) <= EPS),
        "lower": int(total < -EPS),
        "dominated": int(total < -EPS and max(delta) <= 0),
        **{
            f"{k}_loss": int(x < -EPS)
            for k, x in zip(("name", "mask", "link"), delta, strict=True)
        },
    }


def summarize(details):
    totals = []
    for subset in ("total", "seen", "unseen"):
        for state in ("all", "inside", "outside", "unsupported"):
            group = [
                r
                for r in details
                if (subset == "total" or r["unseen"] == int(subset == "unseen"))
                and (state == "all" or r["pool"] == state)
            ]
            if not group:
                continue
            sums = {
                k: sum(x[k] for x in group)
                for k in (
                    "exact",
                    "unavailable",
                    "failed",
                    "identical",
                    "higher",
                    "tied",
                    "lower",
                    "dominated",
                    "name_loss",
                    "mask_loss",
                    "link_loss",
                )
            }
            if sum(
                sums[k]
                for k in (
                    "unavailable",
                    "failed",
                    "identical",
                    "higher",
                    "tied",
                    "lower",
                )
            ) != len(group):
                raise ValueError("Unaccounted design")
            totals.append({"support": subset, "pool": state, "n": len(group), **sums})
    return totals


def run(paired, fit, graphs, variants, scored, out, pilot):
    cfg = read(fit / "protocol.json")
    arch = read(scored / "protocol.json")
    var = read(variants / "protocol.json")
    base = read(graphs / "protocol.json")
    val = paired / "geometry.val.jsonl"
    if (
        cfg["pilot"]
        or base["pilot"]
        or cfg["paired"] != digest(paired / "paired.json")
        or read(paired / "paired.json")["val"]["geometry"]["sha256"] != digest(val)
        or base["fit"] != digest(fit / "protocol.json")
        or base["graphs"] != digest(graphs / "graphs.json")
        or any(
            cfg["files"][k] != digest(fit / k) for k in ("prob.npy", "inventory.npy")
        )
        or var["inputs"] != digest(graphs / "protocol.json")
        or arch["variants"] != digest(variants / "protocol.json")
        or var["code"] != digest(Path(__file__).with_name("joint_boundary_partners.py"))
        or var["decoder"]
        != digest(Path(__file__).with_name("decode_image_incidence.py"))
        or arch["code"] != digest(Path(__file__).with_name("score_joint_boundary.py"))
    ):
        raise ValueError("Changed study")
    dec = Decoder(cfg["vocabulary"])
    lut = {k: j for j, k in enumerate(dec.v)}
    hist = History(np.load(fit / "inventory.npy", allow_pickle=False))
    probs = np.load(fit / "prob.npy", allow_pickle=False)
    audit = [x for x in rows(scored / "scores.csv") if x["arm"] == "conditional"]
    raw = read(graphs / "graphs.json")
    cases = list(records(val))
    if (
        not len(arch["cases"])
        == len(audit)
        == len(raw)
        == len(probs)
        == len(cases)
        == 500
        or sum(int(r["unseen"]) for r in audit) != 111
    ):
        raise ValueError("Wrong denominator")
    details = []
    for idx in range(8 if pilot else 500):
        i = idx + 1
        path = variants / f"case_{i:03d}.json"
        if arch["cases"][idx] != digest(path):
            raise ValueError("Changed case")
        item = read(path)
        g = item["conditional"]
        a = audit[idx]
        if (
            not item["rank"] == int(a["rank"]) == raw[idx]["rank"] == i
            or cases[idx]["split"] != "val"
        ):
            raise ValueError("Wrong case")
        gt = json.loads(target_of(cases[idx]))
        truth = factors(gt)
        hits = assess(g, structure(gt))
        if any(int(a[k]) != hits[k] for k in hits):
            raise ValueError("Changed correspondence")
        p = probs[idx]
        supported = set(truth) <= lut.keys()
        available = {dec.v[j] for j in pool(dec, raw[idx], p)}
        inside = supported and all(k in available for k in truth if k[0] == "mask")
        if [int(inside), int(supported)] != [int(a["in_pool"]), int(a["supported"])]:
            raise ValueError("Wrong support")
        failed = g["status"] != "ok"
        delta = np.zeros(3)
        scores = dict.fromkeys(classify(delta, False, False), 0)
        if not failed:
            chosen = active_masks(g) + [
                ("seam", *x, *y, f) for x, y, f in g["stitches"]
            ]
            current = objective(chosen, lut, dec, hist, p)
            if abs(sum(current) - item["objectives"]["conditional"]) > EPS:
                raise ValueError("Objective mismatch")
            if supported:
                delta = objective(truth, lut, dec, hist, p) - current
                scores = classify(delta, inside, bool(hits["named_exact"]))
        details.append(
            {
                "rank": i,
                "unseen": int(a["unseen"]),
                "pool": (
                    ("inside" if inside else "outside") if supported else "unsupported"
                ),
                "exact": hits["exact"],
                "unavailable": int(not supported),
                "failed": int(failed and supported),
                **scores,
                **dict(zip(("names", "masks", "links"), delta, strict=True)),
            }
        )
    table = summarize(details)
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scores": digest(scored / "scores.csv"),
            "source": digest(scored / "protocol.json"),
            "pilot": pilot,
            "tolerance": EPS,
        },
    )
    write(out / "details.csv", details)
    write(out / "summary.csv", table)
    print("verified", len(details))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "fit", "graphs", "variants", "scored", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    run(**vars(parser.parse_args()))
