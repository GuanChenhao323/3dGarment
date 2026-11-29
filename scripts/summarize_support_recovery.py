"""Compare same-design support policies on repair of the original program seams."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def contrasts(rows, reference):
    if len({r["design"] for r in rows}) != len(rows):
        raise ValueError("Expected one garment per design")
    n = len(rows)
    draws = np.random.default_rng(0).integers(n, size=(5000, n))
    out = {}
    for kind in ("gather", "seam_equal", "joint"):
        denom = np.array(
            [
                int(all(r["broken"].values())) if kind == "joint" else r["broken"][kind]
                for r in rows
            ]
        )
        if not denom.sum():
            continue
        arms = list(rows[0]["arms"])
        vals = {
            k: np.array(
                [
                    r["arms"][k]["joint"]
                    if kind == "joint"
                    else r["arms"][k]["recovered"][kind]
                    for r in rows
                ],
                dtype=int,
            )
            for k in arms
        }
        d = denom[draws].sum(axis=1)
        valid = d > 0
        table = {}
        for k, v in vals.items():
            if np.any(v > denom):
                raise ValueError(
                    "Numerator exceeds original eligible seams or garments"
                )
            diff = vals[reference] - v
            table[k] = {
                "correct": int(v.sum()),
                "reference_minus_arm_pp": float(100 * diff.sum() / denom.sum()),
                "ci95_pp": np.quantile(
                    100 * diff[draws].sum(axis=1)[valid] / d[valid], [0.025, 0.975]
                ).tolist(),
            }
        out[kind] = {"eligible": int(denom.sum()), "arms": table}
    return {"garments": n, "reference": reference, "endpoints": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", default="generator")
    args = p.parse_args()
    ids = json.loads((args.folder / "protocol.json").read_text())["ids"]
    rows = [
        json.loads(
            (
                args.folder / (hashlib.sha256(g.encode()).hexdigest()[:16] + ".json")
            ).read_text()
        )
        for g in ids
    ]
    if [r["id"] for r in rows] != ids:
        raise ValueError("Cohort mismatch")
    record_json(args.out, contrasts(rows, args.reference))
