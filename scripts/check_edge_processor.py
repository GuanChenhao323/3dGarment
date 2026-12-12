"""Verify actual masking and image prompts in all four validation-only configurations."""

import argparse
import json
from pathlib import Path

from edge_program import ARMS, ORDERS
from fit_edge_ablation import check
from predict_stitch_program import digest, read, record_json

from sewable.gen.train import (
    TURN_END,
    load_config,
    load_processor,
    make_collator,
    target_of,
)


def run(source, study, audit):
    check(source, study)
    if read(audit / "protocol.json")["paired"] != digest(source / "paired.json"):
        raise ValueError("Wrong source")
    import csv

    with (audit / "train.csv").open() as f:
        table = list(csv.DictReader(f))
    indices = {1}
    for arm in ARMS:
        indices.add(
            max(
                range(1, len(table) + 1),
                key=lambda i: int(table[i - 1]["links_first_" + arm]),
            )
        )
    cfg = load_config(study / ORDERS[0] / "geometry.json")
    proc = load_processor(cfg)
    collate = make_collator(proc, cfg["data"]["max_length"])
    prefixes = {}
    stats = []
    for order in ORDERS:
        for arm in ARMS:
            with (study / order / (arm + ".train.jsonl")).open() as stream:
                for i, r in enumerate(map(json.loads, stream), 1):
                    if i not in indices:
                        continue
                    batch = collate([r])
                    labels = batch["labels"][0].tolist()
                    answer = [v for v in labels if v >= 0]
                    if (
                        not answer
                        or proc.tokenizer.decode(answer, skip_special_tokens=False)
                        != target_of(r) + TURN_END
                    ):
                        raise ValueError("Mask mismatch")
                    if len(answer) != int(table[i - 1][order + "_" + arm]) + 1:
                        raise ValueError("Token mismatch")
                    prefix = batch["input_ids"][0, : labels.index(answer[0])].tolist()
                    identity = (r["id"], r["images"], prefix)
                    if identity != prefixes.setdefault(i, identity):
                        raise ValueError("Mismatched image or model prefix")
                    stats.append(
                        {
                            "order": order,
                            "arm": arm,
                            "rank": i,
                            "prefix": len(prefix),
                            "tokens": len(labels),
                            "answer": len(answer),
                        }
                    )
    if len(stats) != 4 * len(indices) or collate.stats["truncated"]:
        raise ValueError("Incomplete or truncated data")
    record_json(study / "processor_check.json", stats)
    print(
        "Verified",
        len(stats),
        "real masked targets at ranks",
        sorted(indices),
        "prefixes",
        sorted({x["prefix"] for x in stats}),
        "max sequence",
        max(x["tokens"] for x in stats),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "study", "audit"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.study.resolve(), a.audit.resolve())
