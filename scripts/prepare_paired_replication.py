"""Select an outcome-blind replication roster from validation designs beyond the standing 500."""

import argparse
import hashlib
import heapq
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_recovered_drapes import record_json


def write_inputs(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing replication inputs differ: {path}")
        return
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        stage.write_bytes(content)
        stage.rename(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "sparse", "frozen-protocol", "prior", "bands", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    frozen = json.loads(a.frozen_protocol.read_text())["val_sha256"]
    hashes = [hashlib.sha256(), hashlib.sha256()]
    selected = []
    first = set()
    unique = set()
    count = 0
    with a.clean.open("rb") as c, a.sparse.open("rb") as s:
        for i, lines in enumerate(zip(c, s, strict=True)):
            count += 1
            for h, line in zip(hashes, lines, strict=True):
                h.update(line)
            clean, dirty = map(json.loads, lines)
            gid, name = clean["id"], clean["design_id"]
            if (gid, name) != (dirty["id"], dirty["design_id"]) or any(
                x["split"] != "val" for x in (clean, dirty)
            ):
                raise ValueError("Clean and sparse validation rosters differ")
            if i < 500:
                first.add(name)
                continue
            if "__default_body__" not in gid or name in first:
                continue
            if name in unique:
                raise ValueError("Expected one default-body row per eligible design")
            unique.add(name)
            rank = int.from_bytes(
                hashlib.sha256(("paired-seam-repair-v1/" + name).encode()).digest(),
                "big",
            )
            entry = (-rank, gid, *lines)
            if len(selected) < 128:
                heapq.heappush(selected, entry)
            elif rank < -selected[0][0]:
                heapq.heapreplace(selected, entry)
    keys = ("freeze_v2_len/sft.val.jsonl", "freeze_v2_sparse/sft.val.jsonl")
    if (
        any(h.hexdigest() != frozen[k] for h, k in zip(hashes, keys, strict=True))
        or len(selected) != 128
    ):
        raise ValueError(
            "Validation input fingerprint or eligible sample count differs"
        )
    selected.sort(reverse=True)
    a.out.mkdir(parents=True, exist_ok=True)
    subsets = {}
    for offset, label in ((2, "clean"), (3, "sparse")):
        content = b"".join(r[offset] for r in selected)
        write_inputs(a.out / (label + ".jsonl"), content)
        subsets[label] = hashlib.sha256(content).hexdigest()
    record_json(
        a.out / "protocol.json",
        {
            "source_sha256": dict(
                zip(keys, (h.hexdigest() for h in hashes), strict=True)
            ),
            "total_validation_rows": count,
            "original_designs_excluded": len(first),
            "eligible_distinct_default_body_designs": len(unique),
            "size": 128,
            "ids": [r[1] for r in selected],
            "rank": "ascending SHA256 of paired-seam-repair-v1/ followed by design_id",
            "adapter": "gen_v2_4b/final",
            "subsets_sha256": subsets,
            "prior_sha256": hashlib.sha256(a.prior.read_bytes()).hexdigest(),
            "bands_sha256": hashlib.sha256(a.bands.read_bytes()).hexdigest(),
            "primary": "clean twin boundary MAE <= 1e-6 mm and sparse twin passes independent T0/T1/T2 with lower boundary MAE than raw by >1e-6 mm",
            "new_failure": "same endpoint restricted to source clean check pass and untreated sparse check failure",
            "comparisons": [
                "inferred graph vs same graph without damage gate",
                "inferred vs length and all-equal graph under identical gated routing",
            ],
            "gate": "any training-conditional panel proposal moves a vertex or a supported predicted seam residual lies >3 mm outside its training band",
            "uncertainty": "5000 paired bootstrap resamples of designs, seed 0; report gains and losses",
        },
    )


if __name__ == "__main__":
    main()
