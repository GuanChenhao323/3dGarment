"""Compare recovery and collateral across aligned repair runs, optionally with clean twins."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json
from summarize_support_recovery import contrasts


def run(a):
    rows = {}
    results = {}
    base = None
    for label, arm, damaged, clean in a.arm:
        if label in results:
            raise ValueError("Duplicate arm label")
        root = Path(damaged)
        protocol = json.loads((root / "protocol.json").read_text())
        identity = [protocol[k] for k in ("damage", "clean", "weights")] + [
            sorted(protocol["ids"])
        ]
        if base is None:
            base = identity
        if identity != base:
            raise ValueError("Unmatched damaged geometry, weights or cohort")
        cp = None
        if clean != "-":
            cp = json.loads((Path(clean) / "protocol.json").read_text())
            if (
                cp["damage"] != protocol["clean"]
                or cp["weights"] != protocol["weights"]
                or sorted(cp["ids"]) != base[-1]
            ):
                raise ValueError("Unmatched clean twins")
        values = []
        for gid in base[-1]:
            fname = hashlib.sha256(gid.encode()).hexdigest()[:16] + ".json"
            row = json.loads((root / fname).read_text())
            if row["id"] != gid:
                raise ValueError("Unexpected damaged draft")
            design = gid.split("__")[-1].split(":")[0]
            entry = rows.setdefault(
                gid, {"id": gid, "design": design, "broken": row["broken"], "arms": {}}
            )
            if entry["broken"] != row["broken"]:
                raise ValueError("Program failures differ across runs")
            d = row["arms"][arm]
            retained = True
            if cp is not None:
                twin = json.loads((Path(clean) / fname).read_text())
                if twin["id"] != gid or any(twin["broken"].values()):
                    raise ValueError("Invalid clean twin")
                c = twin["arms"][arm]
                retained = c["lost"] == 0 and c["untouched_over_1mm"] == 0
            joint = (
                all(row["broken"].values())
                and d["recovered"] == row["broken"]
                and d["lost"] == 0
                and d["untouched_over_1mm"] == 0
            )
            entry["arms"][label] = {
                "recovered": d["recovered"],
                "joint": bool(joint and retained),
            }
            values.append([d["mae"], d["lost"], retained])
        results[label] = np.asarray(values)
    if any(m[3] == "-" for m in a.arm) and any(m[3] != "-" for m in a.arm):
        raise ValueError("All arms must use the same clean-preservation requirement")
    summary = contrasts(list(rows.values()), a.reference)
    draws = np.random.default_rng(0).integers(len(rows), size=(5000, len(rows)))
    metric = {}
    for label, values in results.items():
        delta = values - results[a.reference]
        metric[label] = {
            "mean_boundary_mm": float(values[:, 0].mean()),
            "lost_seams": int(values[:, 1].sum()),
            "arm_minus_reference_ci95_boundary_mm": np.quantile(
                delta[:, 0][draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
            "arm_minus_reference_ci95_lost_per_design": np.quantile(
                delta[:, 1][draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
        if a.arm[0][3] != "-":
            metric[label]["retained_clean"] = int(values[:, 2].sum())
    record_json(a.out, {**summary, "metrics": metric, "input_arms": a.arm})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm",
        nargs=4,
        action="append",
        required=True,
        metavar=("LABEL", "ARM", "DAMAGED", "CLEAN_OR_DASH"),
    )
    p.add_argument("--reference", required=True)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args())
