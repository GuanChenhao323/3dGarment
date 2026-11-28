"""Register and evaluate a separate partner-conditioned challenger on the untouched v2 twins."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from evaluate_paired_repair_evidence import effects
from paired_panel_prior import lookup, read_pairs
from panel_shape_prior import load_models
from prepare_recovered_drapes import record_json
from score_paired_replication import (
    NEW_FAILURE,
    PRIMARY,
    VIEWS,
    digest,
    measure_pair,
    save,
    summarize,
)
from score_repair_chain import paired
from trace_sparse_repairs import by_id


def signatures(a):
    src = Path(__file__).resolve().parent
    return {
        "protocol": digest(a.study / "protocol.json"),
        "base": digest(a.base),
        "bands": digest(a.bands),
        "pairs": digest(a.pairs),
        "implementation": {
            k: digest(src / k)
            for k in (
                "replicate_partner_prior.py",
                "paired_panel_prior.py",
                "score_paired_replication.py",
                "repair_with_seam_evidence.py",
                "panel_shape_prior.py",
                "localize_seam_repairs.py",
                "evaluate_paired_repair_evidence.py",
            )
        },
    }


def register(a):
    if any(
        (a.study / p).exists()
        for p in ("pred_clean", "pred_sparse", "repair_scores", "paired_results.json")
    ):
        raise ValueError(
            "Predictions or outcomes already exist for the proposed replication"
        )
    original = json.loads((a.study / "protocol.json").read_text())
    rows = by_id(a.study / "clean.jsonl")
    target = {r["design_id"] for r in rows.values()}
    if len(target) != 128 or list(rows) != original["ids"]:
        raise ValueError("Mismatched prospective roster")
    design_ids = set()
    data_hash = hashlib.sha256()
    with a.train.open("rb") as stream:
        for line in islice(stream, 16000):
            data_hash.update(line)
            row = json.loads(line)
            if row["split"] != "train" or row["meta"].get("perturb_geometry"):
                raise ValueError("Expected clean training records")
            if "__default_body__" in row["id"]:
                design_ids.add(row["design_id"])
    if target & design_ids or len(design_ids) != 8884:
        raise ValueError("Training overlap or different training roster")
    stamps = signatures(a)
    if (
        stamps["base"] != original["prior_sha256"]
        or stamps["bands"] != original["bands_sha256"]
    ):
        raise ValueError("Frozen shared priors differ")
    record_json(
        a.out / "protocol.json",
        {
            "inputs": stamps,
            "fit_window_sha256": data_hash.hexdigest(),
            "training_designs": len(design_ids),
            "overlap": 0,
            "size": 128,
            "method": "attributed",
            "primary": PRIMARY,
            "secondary": NEW_FAILURE,
            "comparisons": [
                "same model and original panel target",
                "same partner target and length rule",
            ],
            "bootstrap": "5000 paired garment resamples, seed 0",
        },
    )


def evaluate(a):
    proto = json.loads((a.out / "protocol.json").read_text())
    if proto["inputs"] != signatures(a):
        raise ValueError(
            "Challenger implementation or inputs changed after registration"
        )
    baseline = json.loads((a.study / "paired_results.json").read_text())
    ids = json.loads((a.study / "protocol.json").read_text())["ids"]
    base = load_models(a.base)["conditional"]
    pairs, bands = read_pairs(a.pairs), training_bands(a.bands, "keyed")
    records, preds = {}, {}
    for v in VIEWS:
        file = a.study / f"pred_{v}" / "raw.jsonl"
        if digest(file) != baseline["inputs"][v]:
            raise ValueError("Original scored predictions changed")
        if (
            digest(a.study / (v + ".jsonl"))
            != json.loads((a.study / "protocol.json").read_text())["subsets_sha256"][v]
        ):
            raise ValueError("Replication records changed")
        records[v], preds[v] = by_id(a.study / (v + ".jsonl")), by_id(file)
        if list(records[v]) != ids or list(preds[v]) != ids:
            raise ValueError("Replication rosters differ")
    baseline_cases = [
        json.loads((a.study / "repair_scores" / f"{i:03d}.json").read_text())
        for i in range(len(ids))
    ]
    if [r["id"] for r in baseline_cases] != ids or any(
        baseline[k] != v for k, v in summarize(baseline_cases).items()
    ):
        raise ValueError("Original scored cases do not reproduce")
    state = a.out / "cases"
    state.mkdir(exist_ok=True)
    record_json(
        a.out / "score_inputs.json",
        {
            "predictions": {v: baseline["inputs"][v] for v in VIEWS},
            "baseline": digest(a.study / "paired_results.json"),
            "protocol": digest(a.out / "protocol.json"),
        },
    )
    cases = []
    for i, (gid, old) in enumerate(zip(ids, baseline_cases, strict=True)):
        path = state / f"{i:03d}.json"
        if not path.exists():
            rr = {v: records[v][gid] for v in VIEWS}
            pp = {v: preds[v][gid] for v in VIEWS}
            priors = {
                v: lookup(json.loads(r["geometry_text"]), base, pairs, proto["method"])[
                    0
                ]
                for v, r in rr.items()
            }
            save(
                path,
                {"id": gid, **measure_pair(rr, pp, base, bands, view_priors=priors)},
            )
        r = json.loads(path.read_text())
        if r["id"] != gid:
            raise ValueError("Wrong cached case")
        for v in VIEWS:
            for k in ("raw_pass", "raw_error"):
                if r[v][k] != old[v][k]:
                    raise ValueError("Reference score differs across studies")
            r[v]["policies"]["original"] = old[v]["policies"]["model"]
        cases.append(r)
    report = {}
    for key in (PRIMARY, NEW_FAILURE, "clean_unchanged", "sparse_check_pass"):
        cohort = [
            r
            for r in cases
            if key != NEW_FAILURE
            or r["clean"]["raw_pass"]
            and not r["sparse"]["raw_pass"]
        ]
        vals = {
            k: np.asarray([effects(r, k)[key] for r in cohort])
            for k in ("model", "original", "length")
        }
        draws = (
            np.random.default_rng(0).integers(len(cohort), size=(5000, len(cohort)))
            if cohort
            else None
        )
        report[key] = {
            "n": len(cohort),
            "counts": {k: int(v.sum()) for k, v in vals.items()},
            "model_minus": {
                k: paired(vals["model"], vals[k], draws) if cohort else None
                for k in ("original", "length")
            },
        }
    save(a.out / "results.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "evaluate"))
    for k in ("study", "out", "pairs", "base", "bands"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--train", type=Path)
    a = parser.parse_args()
    if a.out.resolve() == a.study.resolve():
        parser.error("Challenger requires a separate results directory")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.action == "register":
        if not a.train:
            parser.error("Registration requires the original training window")
        register(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
