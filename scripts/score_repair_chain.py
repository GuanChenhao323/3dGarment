"""Compare standard and capped repair followed by the same edit on the complete eligible cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
from trace_sparse_repairs import by_id


def paired(a, b, draws):
    d = a.astype(int) - b.astype(int)
    return {
        "gain": int((d > 0).sum()),
        "loss": int((d < 0).sum()),
        "difference_pp": float(100 * d.mean()),
        "ci95_pp": (100 * np.percentile(d[draws].mean(1), [2.5, 97.5])).tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("chain", "raw-edits", "repairs", "budget", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    raw = by_id(args.raw_edits)
    if len(raw) != 324:
        raise ValueError("Incomplete reference edit cohort")
    out = {"n": len(raw), "arms": {}}
    rng = np.random.default_rng(0)
    draws = rng.integers(len(raw), size=(5000, len(raw)))
    outcomes = {}
    for rule in ("model", "length", "equal"):
        original = by_id(args.repairs / f"sparse_{rule}.jsonl")
        retry = by_id(args.budget / f"all_{rule}.jsonl")
        rows = by_id(args.chain / f"chain_{rule}.jsonl")
        if (
            len(original) != 500
            or list(retry)
            != [gid for gid, r in original.items() if r.get("solver", {}).get("reason") == "moved_too_much"]
            or list(rows) != list(raw)
        ):
            raise ValueError("Incomplete or reordered inputs")
        extra = sum(
            r[r["selected"]]["joint"]
            for r in retry.values()
            if r.get("selected") in ("clipped", "optimized")
        )
        counts = {
            "standard_repair_all": sum(r["joint"] for r in original.values()),
            "extra_repair_passes": extra,
            "recovered_feasible": sum(r.get("selected") in ("clipped", "optimized") for r in retry.values()),
        }
        endpoints = {}
        for stage in ("raw", "standard", "bounded"):
            edited = []
            chain = []
            for gid, r in rows.items():
                key = stage if stage == "raw" else r.get(stage, "raw")
                result = r["stages"].get(key)
                edit = bool(result and result["edit"]["propagated"])
                if stage == "raw" and edit != raw[gid]["arms"]["full_" + rule]["propagated"]:
                    raise ValueError("Raw edit endpoint differs from fixed reference")
                edited.append(edit)
                chain.append(bool(edit and key != "raw" and result["checks_before_edit"]))
            endpoints[stage] = np.array(chain)
            counts[stage] = {"edits": sum(edited), "repair_then_edit": sum(chain)}
        counts["paired_bounded_vs_standard"] = paired(endpoints["bounded"], endpoints["standard"], draws)
        outcomes[rule] = endpoints["bounded"]
        out["arms"][rule] = counts
    out["bounded_model_vs_control"] = {
        s: paired(outcomes["model"], outcomes[s], draws) for s in ("length", "equal")
    }
    with args.out.open("x") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
