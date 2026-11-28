"""Reserve distinct neutral validation designs for confirming shape-prior results."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id


def register(train, valid, previous):
    excluded = {r["design_id"] for r in by_id(previous).values()}
    excluded.update(r["design_id"] for r in by_id(valid, 500).values())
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
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "valid", "previous", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    record_json(a.out, register(a.train, a.valid, a.previous))
