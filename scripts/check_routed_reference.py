"""Rescore fixed shape-first drape decisions under released and independent native references."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from compare_drape_surfaces import directed, read_surface
from panel_shape_prior import load_models
from repair_with_seam_evidence import repair
from score_drape_cohort import paired
from trace_drape_candidate_selection import record
from trace_sparse_repairs import by_id


def score_case(args, case, record2d, pred, prior, bands):
    gid = case["id"]
    sid = gid.split("__")[-1]
    sources = {
        "raw": (args.solved, "raw"),
        "solved_model": (args.solved, "model"),
        "solved_length": (args.solved, "length"),
        "direct": (args.direct, "direct"),
    }
    decisions = dict(case["choices"])
    gates = {}
    for rule in ("model", "length"):
        _, d = repair(record2d["geometry_text"], pred["text"], rule, prior, bands)
        choices = {"solver": "solved_" + rule, "raw": "raw", "shape": "direct"}
        selected = choices[d["choice"]]
        expected = decisions["routed_" + rule] if d["triggered"] else "raw"
        if selected != expected:
            raise ValueError(f"Archived and replayed decisions differ for {gid}/{rule}")
        decisions["gated_" + rule] = selected
        gates[rule] = d["triggered"]
    native = record(args.solved, gid, "native", args.cfg)
    ref = read_surface(native["drape"]["final_mesh"], 10)
    cache = {}
    candidates = {}
    for name in sorted({"raw", *decisions.values()}):
        study, arm = sources[name]
        spec = study / sid / arm / (sid + "_specification.json")
        data = record(
            study, gid, arm, args.cfg, hashlib.sha256(spec.read_bytes()).hexdigest()
        )
        source = case["candidates"][name]
        release = rerun = None
        if not data.get("failure"):
            dist = data["distance"]
            release = (
                dist["candidate_to_reference"]["mean_mm"]
                + dist["reference_to_candidate"]["mean_mm"]
            ) / 2
            path = Path(data["drape"]["final_mesh"]).resolve()
            if path not in cache:
                mesh = read_surface(path, 10)
                cache[path] = (
                    directed(mesh, ref, 20000, 0)["mean_mm"]
                    + directed(ref, mesh, 20000, 1)["mean_mm"]
                ) / 2
            rerun = cache[path]
        if release != source["surface_mm"]:
            raise ValueError("Released surface control differs from the archive")
        candidates[name] = {
            "pass": source["program_pass"],
            "release": release,
            "rerun": rerun,
        }
    return {"id": gid, "choices": decisions, "gates": gates, "candidates": candidates}


def endpoints(rows, ref):
    successes = {}
    out = {}
    for name in rows[0]["choices"]:
        chosen = [r["candidates"][r["choices"][name]] for r in rows]
        raw = [r["candidates"]["raw"][ref] for r in rows]
        usable = [
            (c[ref], b)
            for c, b in zip(chosen, raw, strict=True)
            if c[ref] is not None and b is not None
        ]
        win = [
            c["pass"] and c[ref] is not None and b is not None and c[ref] <= b + 1e-6
            for c, b in zip(chosen, raw, strict=True)
        ]
        successes[name] = np.array(win, dtype=int)
        out[name] = {
            "n": len(rows),
            "checked": sum(c["pass"] for c in chosen),
            "joint": sum(win),
            "surface_delta_mm": paired([x for x, _ in usable], [y for _, y in usable]),
        }
    for route in ("routed", "gated"):
        delta = successes[route + "_model"] - successes[route + "_length"]
        boot = np.random.default_rng(0).choice(delta, (5000, len(delta))).mean(axis=1)
        out[route + "_difference"] = {
            "gained": int(np.sum(delta > 0)),
            "lost": int(np.sum(delta < 0)),
            "mean": float(delta.mean()),
            "paired_ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
        }
    return out


def both_references(rows):
    result = {}
    for name in rows[0]["choices"]:
        preserved, improved = [], []
        for row in rows:
            c = row["candidates"][row["choices"][name]]
            raw = row["candidates"]["raw"]
            if c["pass"] and all(
                c[k] is not None and raw[k] is not None for k in ("rerun", "release")
            ):
                worst = max(c[k] - raw[k] for k in ("rerun", "release"))
                if worst <= 1e-6:
                    preserved.append(row["id"])
                if worst < -1e-6:
                    improved.append(row["id"])
        result[name] = {
            "pass_and_both_no_worse": preserved,
            "pass_and_both_strictly_better": improved,
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "direct",
        "solved",
        "config",
        "records",
        "predictions",
        "prior",
        "bands",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.cfg = hashlib.sha256(a.config.read_bytes()).hexdigest()
    archived = json.loads((a.direct / "summary.json").read_text())
    ids = [r["id"] for r in archived["cases"]]
    if len(set(ids)) != 36 or any(
        (s / "ids.txt").read_text().splitlines() != ids for s in (a.direct, a.solved)
    ):
        raise ValueError("Expected matched full prespecified drape cohort")
    recs, preds = by_id(a.records, 500), by_id(a.predictions)
    prior = load_models(a.prior)["conditional"]
    bands = training_bands(a.bands, "keyed")
    cases = []
    for r in archived["cases"]:
        i = r["id"] + ":geo2con"
        cases.append(score_case(a, r, recs[i], preds[i], prior, bands))
    summary = {ref: endpoints(cases, ref) for ref in ("release", "rerun")}
    if any(
        summary["release"][k]["joint"] != archived["all_36"]["policies"][k]["joint"]
        for k in ("routed_model", "routed_length")
    ):
        raise ValueError("Original joint totals did not reproduce")
    with a.out.open("x") as f:
        json.dump(
            {
                "all": summary,
                "both_references": both_references(cases),
                "postpilot": {ref: endpoints(cases[3:], ref) for ref in summary},
                "cases": cases,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
