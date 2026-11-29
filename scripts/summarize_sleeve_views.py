"""Joint accuracy on matched clean, sparse and broad views of each held-out sleeve."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def summarize(study):
    out = {}
    for model in ("paired", "invariant"):
        grouped = {}
        for row in study["traces"]:
            if row["model"] == model:
                views = grouped.setdefault(row["id"], {})
                if row["view"] in views:
                    raise ValueError("Repeated garment/view")
                views[row["view"]] = row
        for label in (
            "all",
            "same_factor",
            "different_over_3mm",
            "different_operator",
            "different_within_3mm",
        ):
            rows = []
            for rid, v in sorted(grouped.items()):
                if (
                    set(v) != {"clean", "sparse", "broad"}
                    or len({json.dumps(r["edge"]) for r in v.values()}) != 1
                ):
                    raise ValueError("Different selected target across views")
                if label == "all" or v["clean"]["program_across_sides"] == label:
                    rows.append(v)
            if not rows:
                continue
            scores = {}
            ix = np.random.default_rng(0).integers(len(rows), size=(5000, len(rows)))
            for arm in rows[0]["clean"]["scores"]:
                scores[arm] = np.array(
                    [all(r["scores"][arm] for r in v.values()) for v in rows], int
                )
            stats = {}
            for arm, values in scores.items():
                d = values - scores["original"]
                stats[arm] = {
                    "all_views": int(values.sum()),
                    "gain": int((d > 0).sum()),
                    "loss": int((d < 0).sum()),
                    "paired_difference_ci95_pp": (
                        100 * np.quantile(d[ix].mean(axis=1), [0.025, 0.975])
                    ).tolist(),
                }
            out[model + "_" + label] = {"n": len(rows), "arms": stats}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--registration", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    study = json.loads(a.study.read_text())
    if a.registration:
        reg = json.loads(a.registration.read_text())
        if any(study[k] != reg[k] for k in ("source", "roster", "calibration")):
            raise ValueError("Different registered rule, cohort or calibration")
        if "factor_model" in reg and reg["factor_model"] != study["factor_model"]:
            raise ValueError("Different registered bilateral model")
    record_json(a.out, summarize(study))
