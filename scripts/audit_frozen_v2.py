"""Verify the complete D-046 validation artifacts and publish the paired v2 results."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from ablation_grade import paired_bootstrap
from run_chunked_validation import digest, verified_predictions

ARMS = {
    "clean": ("len", "final"),
    "pert": ("pert", "final"),
    "sparse": ("sparse", "final"),
    "ckpt5250_pert": ("pert", "checkpoint-5250"),
}
checked_digest = lru_cache(maxsize=None)(digest)


def read(path):
    return json.loads(path.read_text())


def audit(root, name, protocol, ids, dataset_view, adapter_name, batch):
    path = root / name
    if not (path / "complete").is_file():
        raise ValueError(f"Incomplete frozen arm {name}")
    manifest = read(path / "batch_protocol.json")
    records = Path(manifest["records"])
    expected = f"freeze_v2_{dataset_view}/sft.val.jsonl"
    adapter = Path(manifest["adapter"])
    if (
        manifest["ids"] != ids
        or manifest["revision"] != protocol["revision"]
        or manifest["batch_size"] != batch
        or adapter.name != adapter_name
        or "/".join(records.parts[-2:]) != expected
        or manifest["records_sha256"] != protocol["val_sha256"][expected]
        or checked_digest(records) != manifest["records_sha256"]
        or checked_digest(adapter / "adapter_model.safetensors")
        != manifest["adapter_sha256"]
        or checked_digest(adapter / "adapter_config.json")
        != manifest["adapter_config_sha256"]
    ):
        raise ValueError(f"Data, predictor or adapter differs in {name}")
    raw = verified_predictions(path / "raw.jsonl", ids)
    g = read(path / "grade.json")
    b = g["views"]["b"]
    check = g["view_check"]["views"]["b"]
    summary = read(path / "summary.json")
    if (
        not check["ok"]
        or check["exempt"]
        or check["shared"] != len(ids)
        or b["n"] != len(ids)
        or summary["n"] != len(ids)
        or g["view_check"]["prediction_records"] != str(records)
        or b["records"] != str(records)
        or summary["adapter"] != str(adapter)
        or [r["id"] for r in b["per_record"]] != ids
        or set(b["missing"]).intersection(ids)
        or Path(g["raw"]).resolve() != (path / "raw.jsonl").resolve()
    ):
        raise ValueError(f"Independent grade coverage differs in {name}")
    for r in raw:
        key = r["id"].split(":")[0]
        for directory in ("pred", "gt"):
            for suffix in ("constraints", "pattern"):
                if not (path / directory / f"{key}.{suffix}.json").is_file():
                    raise ValueError(f"Missing decoded artifact in {name}")
    metrics = {
        k: v for k, v in b.items() if k not in ("missing", "per_record", "records")
    }
    return manifest, g, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    p = read(args.root / "protocol.json")
    ids = p["ids"]
    if len(ids) != p["n"] or len(set(ids)) != 500 or len(ids) != 500:
        raise ValueError("Invalid frozen roster")
    results, manifests, grades = {}, {}, {}
    for name, (view, adapter) in ARMS.items():
        manifests[name], grades[name], results[name] = audit(
            args.root, name, p, ids, view, adapter, 8
        )
    if len({v["config_sha256"] for v in manifests.values()}) != 1:
        raise ValueError("Different decoder configurations")
    hashes = [manifests[k]["adapter_sha256"] for k in ARMS]
    if len(set(hashes[:3])) != 1 or hashes[-1] == hashes[0]:
        raise ValueError("Mismatched final/checkpoint weights")
    ck = grades["ckpt5250_pert"]
    reference = grades["pert"]
    expected_path = args.root / "pert" / "grade.json"
    paired = paired_bootstrap(
        ck["views"]["b"]["per_record"], reference["views"]["b"]["per_record"]
    )
    if (
        Path(ck["compare"]["against"]).resolve() != expected_path.resolve()
        or not paired
        or ck["compare"]["b"] != paired
        or any(r["n"] != 500 for r in paired.values())
    ):
        raise ValueError("Frozen checkpoint contrast failed")
    with args.out.open("x") as f:
        json.dump(
            {
                "n_per_arm": 500,
                "arms": results,
                "checkpoint_5250_minus_final_broad": paired,
                "adapter_digests": dict(zip(ARMS, hashes, strict=True)),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
