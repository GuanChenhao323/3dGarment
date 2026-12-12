"""Post-hoc evaluation of predicted boundary/partner decisions. All failures stay in the cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from decode_image_incidence import Decoder
from diagnose_image_inventory import assess
from fit_image_incidence import factors
from joint_boundary_partners import MODES, pool
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

from sewable.gen.train import target_of

ARMS = ("joint", "rerank", *MODES)
METRICS = ("exact", "mask_exact", "named_exact", "names", "roster", "pair_f1")
TOTALS = (
    "valid",
    "search_failed",
    "empty",
    "same_graph",
    "supported",
    "in_pool",
    "names",
    "roster",
    "mask_exact",
    "named_exact",
    "exact",
    "tp",
    "pred",
    "target",
)


def tables(data):
    summary = []
    effects = []
    idx = {(r["rank"], r["arm"]): r for r in data}
    ids = sorted({r["rank"] for r in data})
    if len(data) != len(idx) or set(idx) != {(i, m) for i in ids for m in ARMS}:
        raise ValueError("Unpaired design")
    for i in ids:
        for k in ("unseen", "supported", "in_pool", "target"):
            if len({idx[i, m][k] for m in ARMS}) != 1:
                raise ValueError("Mixed split or target")
    for support in ("total", "seen", "unseen"):
        group = [
            i
            for i in ids
            if support == "total"
            or idx[i, "joint"]["unseen"] == int(support == "unseen")
        ]
        if not group:
            continue
        n = len(group)
        for m in ARMS:
            g = [idx[i, m] for i in group]
            count = {k: sum(r[k] for r in g) for k in TOTALS}
            if count["valid"] + count["search_failed"] + count["empty"] != n:
                raise ValueError("Missing outcomes")
            summary.append(
                {
                    "support": support,
                    "method": m,
                    "n": n,
                    **count,
                    "mean_pair_f1_ppm": round(1e6 * sum(r["pair_f1"] for r in g) / n),
                }
            )
        for m in MODES:
            for control in ("joint", "rerank"):
                delta = np.array(
                    [
                        [idx[i, m][k] - idx[i, control][k] for k in METRICS]
                        for i in group
                    ]
                )
                for k, col, (mu, lo, hi) in zip(
                    METRICS, delta.T, interval(delta), strict=True
                ):
                    effects.append(
                        {
                            "support": support,
                            "method": m,
                            "control": control,
                            "metric": k,
                            "n": n,
                            "higher": int((col > 0).sum()),
                            "lower": int((col < 0).sum()),
                            "tied": int((col == 0).sum()),
                            "ppm": mu,
                            "lo_ppm": lo,
                            "hi_ppm": hi,
                        }
                    )
    return summary, effects


def run(paired, fit, graphs, reranked, structure_audit, variants, out, pilot):
    src = paired / "geometry.val.jsonl"
    cfg = read(fit / "protocol.json")
    base = read(graphs / "protocol.json")
    old = read(structure_audit / "protocol.json")
    fixed = read(reranked / "protocol.json")
    new = read(variants / "protocol.json")
    if (
        cfg["pilot"]
        or base["pilot"]
        or fixed["pilot"]
        or base["fit"] != digest(fit / "protocol.json")
        or base["graphs"] != digest(graphs / "graphs.json")
        or fixed["graphs"] != digest(reranked / "graphs.json")
        or cfg["files"]["prob.npy"] != digest(fit / "prob.npy")
        or cfg["paired"] != digest(paired / "paired.json")
        or read(paired / "paired.json")["val"]["geometry"]["sha256"] != digest(src)
        or old["rows"] != digest(structure_audit / "rows.csv")
        or not old["plans"]
        == new["inputs"]
        == fixed["original"]
        == digest(graphs / "protocol.json")
        or new["code"] != digest(Path(__file__).with_name("joint_boundary_partners.py"))
    ):
        raise ValueError("Source or implementation changed")
    d = Decoder(cfg["vocabulary"])
    vocab = set(d.v)
    probs = np.load(fit / "prob.npy", allow_pickle=False)
    prior = read(graphs / "graphs.json")
    rescore = read(reranked / "graphs.json")
    audit = [r for r in rows(structure_audit / "rows.csv") if r["method"] == "joint"]
    cases = list(records(src))
    if (
        not len(probs) == len(prior) == len(audit) == len(rescore) == len(cases) == 500
        or sum(int(r["unseen"]) for r in audit) != 111
    ):
        raise ValueError("Unexpected sample size")
    hashes = []
    data = []
    for i in range(1, 1 + (8 if pilot else 500)):
        item = variants / f"case_{i:03d}.json"
        hashes.append(digest(item))
        v = read(item)
        a = audit[i - 1]
        raw = prior[i - 1]
        other = rescore[i - 1]
        if (
            not v["rank"] == int(a["rank"]) == raw["rank"] == other["rank"] == i
            or cases[i - 1]["split"] != "val"
        ):
            raise ValueError("Mixed validation inputs")
        gt = json.loads(target_of(cases[i - 1]))
        reference = structure(gt)
        truth = set(factors(gt))
        pool_ids = pool(d, raw, probs[i - 1])
        if len(pool_ids) != v["masks"] or int(truth <= vocab) != int(a["supported"]):
            raise ValueError("Incorrect pool")
        available = int(
            truth <= vocab
            and {k for k in truth if k[0] == "mask"} <= {d.v[j] for j in pool_ids}
        )
        plans = {
            "joint": raw["joint"],
            "rerank": other["joint"],
            **{m: v[m] for m in MODES},
        }
        for m, g in plans.items():
            if g["status"] not in ("ok", "empty", "search_failed"):
                raise ValueError("Unrecognized output")
            r = assess(g, reference)
            if m == "joint" and any(
                r[k] != int(a[k]) for k in ("exact", "roster", "tp", "pred", "valid")
            ):
                raise ValueError("Changed baseline")
            if r["named_exact"] and not available:
                raise ValueError("Unavailable reference recovered")
            data.append(
                {
                    "rank": i,
                    "arm": m,
                    "unseen": int(a["unseen"]),
                    "supported": int(a["supported"]),
                    "in_pool": available,
                    "target": len(reference[1]),
                    "same_graph": int(g == raw["joint"]),
                    "search_failed": int(g["status"] == "search_failed"),
                    "empty": int(g["status"] == "empty"),
                    "pair_f1": 2 * r["tp"] / (r["pred"] + len(reference[1])),
                    **r,
                }
            )
    summary, effects = tables(data)
    out.mkdir(parents=True, exist_ok=False)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "variants": digest(variants / "protocol.json"),
            "reranked": digest(reranked / "protocol.json"),
            "audit": digest(structure_audit / "protocol.json"),
            "cases": hashes,
        },
    )
    write(out / "scores.csv", data)
    write(out / "summary.csv", summary)
    write(out / "contrasts.csv", effects)
    print("complete", len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "fit",
        "graphs",
        "reranked",
        "structure_audit",
        "variants",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
