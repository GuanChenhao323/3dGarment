"""Reserve unseen-by-development design IDs before paired image-only model fitting.

Store paths and ranks on the server. This script never hands a reference pattern to inference.
"""

import argparse
import hashlib
import json
from pathlib import Path

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from transfer_sleeve_witnesses import cap_edges

from sewable.gen.stitch_program import compact

SALT = "E1-stitch-program-20261212-v1/"
SCREENS = [
    "clean",
    "geomonly",
    "f1",
    "f1_ood",
    "f1_pert",
    "f1_sparse",
    "f1_v2",
    "f1_v2_pert",
    "f1_v2_sparse",
    "f3i",
    "f3ii",
    "f3ii_ood",
    "f3ii_pert",
    "f3ii_sparse",
    "legacy25",
    "perturbed",
    "freeze_v2_len_probe_unseen",
    "freeze_v2_len_probe_seen",
    "freeze_len_probe_unseen",
    "freeze_probe_unseen",
    "freeze_sparse_probe_unseen",
    "freeze_pert_probe_unseen",
    "freeze_v2_pert_probe_unseen",
    "freeze_v2_sparse_probe_unseen",
]


def reserve(root, out):
    sources = {}

    def rows(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for line in f:
                h.update(line)
                yield json.loads(line)
        sources[str(path.relative_to(root))] = h.hexdigest()

    split_file = root / "shards_full/splits.json"
    full = json.loads(split_file.read_bytes())["splits"]
    allowed = set(full["test"]["designs"])
    if allowed.intersection(full["train"]["designs"]) or allowed.intersection(
        full["val"]["designs"]
    ):
        raise ValueError("Design overlap")
    test = root / "sft/freeze_v2_len/sft.test.jsonl"
    available = {}
    screened = set()
    for r in rows(test):
        key = r["design_id"]
        if (
            key in available
            or key not in allowed
            or r["split"] != "test"
            or key != r["garment_id"].split("__")[-1]
            or r["task"] != "geo2con"
        ):
            raise ValueError("Unexpected holdout record")
        (image,) = r["images"]
        available[key] = {
            "design_id": key,
            "garment_id": r["garment_id"],
            "images": [image],
        }
        if len(cap_edges(json.loads(r["geometry_text"]))) == 4:
            screened.add(key)
    d = root / "independent_unilateral_3cf2e0a"
    old = json.loads((d / "protocol.json").read_text())
    last = json.loads((d / "seventh_residual_bc6c682/protocol.json").read_text())
    if (
        old["manifests"]["test"] != sources[str(test.relative_to(root))]
        or old["counts"]["eligible_geometry"] != len(screened)
        or last["positions"][-1] != len(screened)
    ):
        raise ValueError("Prior screening window changed")
    exposed = set()
    exclusions = {}
    for name in SCREENS:
        ids = {r["design_id"] for r in rows(root / f"sft/{name}/sft.test.jsonl")}
        exclusions[name] = len(ids.intersection(available))
        exposed.update(ids)
    for name in ("harvest_pilot2000", "harvest_pilot2000_d019"):
        ids = {
            r.get("design_id") or r["id"].split("__")[-1]
            for r in rows(root / name / "harvest_index.jsonl")
        }
        exclusions[name] = len(ids.intersection(available))
        exposed.update(ids)
    census = sorted(
        p.name.removesuffix(".pattern.json")
        for p in (root / "harvest_e0_gt").glob("*.pattern.json")
    )
    if len(census) != 2430:
        raise ValueError("Incomplete census")
    sources["census_names"] = hashlib.sha256(compact(census).encode()).hexdigest()
    census_ids = {k.split("__")[-1] for k in census}
    exclusions["census"] = len(census_ids.intersection(available))
    exposed.update(census_ids)
    remaining = available.keys() - exposed - screened
    selected = sorted(
        remaining, key=lambda k: hashlib.sha256((SALT + k).encode()).digest()
    )[:2000]
    if (
        len(selected) != 2000
        or len({available[k]["images"][0] for k in selected}) != 2000
    ):
        raise ValueError("Insufficient independent inputs")
    out.mkdir(parents=True, exist_ok=False)
    prompts = out / "inputs.jsonl"
    with prompts.open("x") as f:
        for rank, k in enumerate(selected, 1):
            f.write(compact({"rank": rank, **available[k]}) + "\n")
    summary = {
        "n": len(selected),
        "eligible": len(remaining),
        "starting": len(available),
        "prior_test_union": len(exposed.intersection(available)),
        "cap_screen": len(screened),
        "overlap": len(exposed & screened),
        "inputs_sha256": digest(prompts),
    }
    record_json(
        out / "reservation.json",
        {
            "sources": sources,
            "excluded_intersections": exclusions,
            "split_sha256": digest(split_file),
            "code": digest(Path(__file__)),
            "salt": SALT,
            **summary,
        },
    )
    print(compact(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    reserve(args.root, args.out)
