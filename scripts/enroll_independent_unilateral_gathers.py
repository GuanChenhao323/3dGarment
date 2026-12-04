"""Freeze a bounded, training- and validation-disjoint test cohort before scoring edits."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from transfer_sleeve_witnesses import cap_edges


def split_candidates(freeze):
    hashes = {}
    excluded = set()
    for split in ("train", "val"):
        sha = hashlib.sha256()
        with (freeze / f"sft.{split}.jsonl").open("rb") as f:
            for line in f:
                sha.update(line)
                excluded.add(json.loads(line)["garment_id"].split("__")[-1])
        hashes[split] = sha.hexdigest()
    source = freeze / "sft.test.jsonl"
    hashes["test"] = digest(source)
    candidates = {}
    with source.open() as f:
        for line in f:
            row = json.loads(line)
            gid = row["garment_id"]
            _, body, sid = gid.split("__")
            if (
                sid in excluded
                or body != "default_body"
                or row["task"] != "geo2con"
                or row["compact_mirror"]
                or len(cap_edges(json.loads(row["geometry_text"]))) != 4
            ):
                continue
            if sid in candidates:
                raise ValueError("Ambiguous held-out design identifier")
            candidates[sid] = gid
    ordered = sorted(
        candidates.values(), key=lambda g: hashlib.sha256(g.encode()).digest()
    )
    return hashes, ordered


def run(a):
    hashes, candidates = split_candidates(a.freeze)
    previous = (
        json.loads((a.include_zero_and_two / "protocol.json").read_text())
        if a.include_zero_and_two
        else None
    )
    if previous and previous["manifests"] != hashes:
        raise ValueError("Different test window")
    roster = []
    enrolled_by_count = Counter()
    counts = Counter()
    for gid in candidates[:192]:
        folder = a.data.joinpath(*gid.split("__"))
        cfg = folder / (folder.name + "_design_params.yaml")
        counts["configs_opened"] += 1
        d = load_yaml(cfg)["design"]
        if not d["left"]["enable_asym"]["v"]:
            continue
        q = [section["sleeve"]["connect_ruffle"]["v"] for section in (d["left"], d)]
        if min(q) < 1:
            raise ValueError("Unexpected sleeve compression")
        count = sum(v > 1 for v in q)
        if previous:
            if enrolled_by_count[count] >= 9:
                continue
            roster.append(
                {
                    "gid": gid,
                    "design": digest(cfg),
                    "mask": "".join(str(int(v > 1)) for v in q),
                }
            )
            enrolled_by_count[count] += 1
            continue
        if min(q) != 1 or max(q) <= 1:
            continue
        roster.append(
            {"gid": gid, "design": digest(cfg), "side": "right" if q[1] > 1 else "left"}
        )
        if len(roster) == 16:
            break
    if previous:
        kept = [
            (r["gid"], r["design"], r["mask"])
            for r in roster
            if r["mask"] in ("01", "10")
        ]
        expected = [
            (r["gid"], r["design"], {"left": "10", "right": "01"}[r["side"]])
            for r in previous["roster"]
        ]
        if (
            kept != expected
            or counts["configs_opened"] != previous["counts"]["configs_opened"]
        ):
            raise ValueError(
                "Original nine unilateral designs or bounded window changed"
            )
    counts["eligible_geometry"] = len(candidates)
    counts["enrolled"] = len(roster)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "implementation": digest(Path(__file__)),
            "manifests": hashes,
            "counts": dict(counts),
            "roster": roster,
        },
    )
    print(
        dict(counts),
        dict(Counter(r["mask"] if previous else r["side"] for r in roster)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "data", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--include-zero-and-two", type=Path)
    run(parser.parse_args())
