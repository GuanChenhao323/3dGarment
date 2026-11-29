"""Reserve distinct neutral validation designs for confirming shape-prior results."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id


def register(train, valid, previous, excluded_rosters=(), experiment="shape"):
    excluded = {r["design_id"] for r in by_id(previous).values()}
    excluded.update(r["design_id"] for r in by_id(valid, 500).values())
    reserved = {
        gid for path in excluded_rosters for gid in json.loads(path.read_text())["ids"]
    }
    if reserved:
        with valid.open() as f:
            found = {
                r["id"]: r["design_id"]
                for r in map(json.loads, f)
                if r["id"] in reserved
            }
        if found.keys() != reserved or len(set(found.values())) != len(reserved):
            raise ValueError("Unrecognized or duplicate design in reserved roster")
        excluded.update(found.values())
    training = set()
    digest = hashlib.sha256()
    with train.open("rb") as f:
        for line in islice(f, 16000):
            digest.update(line)
            r = json.loads(line)
            if r["split"] != "train":
                raise ValueError("Unexpected training split")
            training.add(r["design_id"])
    ids = []
    designs = set()
    with valid.open() as f:
        for r in map(json.loads, f):
            design = r["design_id"]
            if r["split"] != "val" or r["meta"].get("perturb_geometry"):
                raise ValueError("Expected the clean validation file")
            if (
                "__default_body__" in r["id"]
                and design not in excluded
                and design not in designs
                and design not in training
            ):
                ids.append(r["id"])
                designs.add(design)
                if len(ids) == 500:
                    break
    if len(ids) != 500:
        raise ValueError("Insufficient distinct held-out designs")
    return {
        "ids": ids,
        "excluded_prior_designs": len(excluded),
        "training_designs_checked": len(training),
        "training_prefix_sha256": digest.hexdigest(),
        "primary": "Both altered seam lengths within 3 mm on sparse hidden damage",
        "preservation": "New seam pairs with either length error over 3 mm on clean inputs",
        "baselines": [
            "attributed sewn neighbor",
            "shuffled opposite-panel training pairs",
        ],
        **(
            {
                "excluded_rosters_sha256": [
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in excluded_rosters
                ],
            }
            if excluded_rosters
            else {}
        ),
        **(
            {
                "primary": "Directed ease-to-gather changes supported by both possible restored edge lengths",
                "preservation": "Promoted non-gathers on clean, sparse and broad views",
                "baselines": [
                    "observed length",
                    "one-sided agreement",
                    "two-sided agreement",
                ],
            }
            if experiment == "contextual"
            else {}
        ),
        **(
            {
                "primary": "Directed gather recovery and false promotions among observed ease seams in the frozen borderline ratio band",
                "preservation": "Clean-view gains and losses under the same operator decision",
                "baselines": [
                    "unchanged length rule",
                    "two-edge agreement",
                    "unanimous topology",
                    "unanimous masked neighbors",
                ],
                "comparison": "Compare each operator prior alone and intersected with two-edge agreement. Use at least 15 distinct clean training designs. Use median donor factor for each prior alone.",
            }
            if experiment in ("operator", "transfer")
            else {}
        ),
        **(
            {
                "primary": "Compare named topology with anonymous structural gather votes on all borderline observed ease seams",
                "transfer": "Three rounds of typed boundary and stitch adjacency. Require 15 distinct unanimous training designs. Exclude all donors with the query's anonymous whole-garment fingerprint in the transfer arm.",
                "endpoints": [
                    "coverage",
                    "correct direction",
                    "false gather",
                    "graded gains and losses",
                    "garment-paired interval",
                ],
            }
            if experiment == "transfer"
            else {}
        ),
        **(
            {
                "primary": "All newly failing equal seams and still-valid unequal gathers correct on the same garment, including the 3 mm gather sewing-line endpoint",
                "preservation": "Count both falsely erased gathers and newly failing equal seams attributed to fullness",
                "baselines": [
                    "observed lengths",
                    "unanimous named construction",
                    "anonymous roles with all donors",
                    "anonymous roles excluding the query layout",
                ],
                "donors": "At least 15 distinct clean training designs agree on operator and, when directed, the structural long side. Unsupported roles fall back to observed lengths.",
            }
            if experiment == "mixed"
            else {}
        ),
        **(
            {
                "primary": "All newly failing equal seams and still-valid unequal gathers correct within 3 mm on the same garment",
                "preservation": "Score all formerly valid unequal gathers stratified by new program failure",
                "baselines": [
                    "length",
                    "local neural predictor",
                    "sewn-panel neural predictor",
                    "training-matched retrieval",
                ],
                "training": "First 16000 mixed training records, five epochs, fixed weights after the last epoch, anonymous features. Identical batches and seeds for both neural arms.",
            }
            if experiment == "learned"
            else {}
        ),
        **(
            {
                "primary": "Directed gather recovery within 3 mm on all initially valid, unequal program gathers newly broken by corruption",
                "preservation": "Recovery of still-valid gathers and joint same-garment success",
                "baselines": [
                    "same network and paired supervised examples without consistency",
                    "observed length",
                ],
                "training": "First 16000 aligned clean training rows plus one sparse or broad twin per row, selected by ID hash. Five epochs with seed zero. Compare a detached clean-output teacher to ordinary joint supervision at identical batch order and update count.",
            }
            if experiment == "invariance"
            else {}
        ),
        **(
            {
                "primary": "Directed factor within 3 mm across all clean-valid unequal gathers, separately reporting newly failed and still valid",
                "preservation": "Whole-garment joint outcome; evaluate changes in both strata and both views",
                "baselines": [
                    "paired coefficients",
                    "invariant coefficients on paired directions",
                    "constant learned blend",
                ],
                "training": "Freeze both paired models. Use calibration designs after the 16000-row prefix, excluded by design. Fit a constant and a conditional mixture of reciprocal factors on clean and damaged training twins. Keep the original paired types and side assignments.",
            }
            if experiment == "factor_gate"
            else {}
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "valid", "previous", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--exclude-roster", type=Path, action="append", default=[])
    p.add_argument(
        "--experiment",
        choices=(
            "shape",
            "contextual",
            "operator",
            "transfer",
            "mixed",
            "learned",
            "invariance",
            "factor_gate",
        ),
        default="shape",
    )
    a = p.parse_args()
    record_json(
        a.out, register(a.train, a.valid, a.previous, a.exclude_roster, a.experiment)
    )
