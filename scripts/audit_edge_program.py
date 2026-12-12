"""Check every frozen training or validation target. No predictions and no test input."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from edge_program import ARMS, ORDERS, compile_text, encode
from predict_stitch_program import digest, read, record_json

from sewable.gen.train import target_of


def lengths(tok, s):
    return len(tok.encode(s, add_special_tokens=False).ids)


def evaluate(pair, tok, strict=False):
    texts = {arm: target_of(row) for arm, row in zip(ARMS, pair, strict=True)}
    g, p = [json.loads(texts[k]) for k in ARMS]
    if g != {k: v for k, v in p.items() if k != "relations"}:
        raise ValueError("Mismatched geometry")
    stats = {"panels": len(g["panels"]), "stitches": len(g["stitches"])}
    for arm, obj in zip(ARMS, (g, p), strict=True):
        stats["original_" + arm] = lengths(tok, texts[arm])
        for order in ORDERS:
            text = encode(obj, arm, order)
            if compile_text(text, arm, order, strict=strict) != texts[arm]:
                raise ValueError("Changed target")
            plan = json.loads(text)
            stats[order + "_" + arm] = lengths(tok, text)
            if order == ORDERS[0]:
                stats["links_" + arm] = lengths(
                    tok, json.dumps(plan["links"], separators=(",", ":"))
                )
                if arm == "geometry":
                    bare = plan
                else:
                    plan["links"] = [
                        [x[0] if isinstance(x, list) else x for x in row]
                        for row in plan["links"]
                    ]
                    if bare != plan:
                        raise ValueError("Changed shape or pointer")
    pending = 0
    widest = 0
    ranks = []
    for row in bare["links"]:
        for x in row:
            if x < 0:
                pending += 1
            if x > 0:
                pending -= 1
                ranks.append(x)
            widest = max(widest, pending)
    if pending or len(ranks) != stats["stitches"]:
        raise ValueError("Invalid pointer set")
    stats.update(max_live=widest, max_rank=max(ranks), most_recent=ranks.count(1))
    return stats


def audit(paired, model, out):
    from tokenizers import Tokenizer

    manifest = read(paired / "paired.json")
    if digest(model / "tokenizer.json") != manifest["tokenizer"]:
        raise ValueError("Tokenizer changed")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "codec": digest(Path(__file__).with_name("edge_program.py")),
            "paired": digest(paired / "paired.json"),
        },
    )
    for split in ("train", "val"):
        paths = [paired / f"{arm}.{split}.jsonl" for arm in ARMS]
        if any(
            digest(f) != manifest[split][arm]["sha256"]
            for arm, f in zip(ARMS, paths, strict=True)
        ):
            raise ValueError("Changed training input")
        rows = []
        with paths[0].open() as a, paths[1].open() as b:
            for i, pair in enumerate(
                zip(map(json.loads, a), map(json.loads, b), strict=True), 1
            ):
                if (
                    pair[0]["id"] != pair[1]["id"]
                    or pair[0]["messages"][:-1] != pair[1]["messages"][:-1]
                    or any(r["split"] != split for r in pair)
                ):
                    raise ValueError("Wrong input pairing")
                rows.append(evaluate(pair, tok, strict=manifest["smoke"]))
                if i % 500 == 0:
                    print(split, i, flush=True)
        if len(rows) != manifest["sizes"][split]:
            raise ValueError("Incomplete split")
        totals = Counter()
        for row in rows:
            totals.update(row)
        maxima = {k: max(x[k] for x in rows) for k in rows[0]}
        for arm in ARMS:
            a, b = [o + "_" + arm for o in ORDERS]
            if (
                max(maxima[a], maxima[b]) > manifest["max_new_tokens"]
                or totals["original_" + arm] != manifest[split][arm]["total"]
            ):
                raise ValueError("Token budget changed")
        summary = {
            "n": len(rows),
            "total": dict(totals),
            "max": maxima,
            "different_order_length": {
                k: sum(x["links_first_" + k] != x["shapes_first_" + k] for x in rows)
                for k in ARMS
            },
        }
        with (out / f"{split}.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        record_json(out / f"{split}.json", summary)
        print(split, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("paired", "model", "out"):
        p.add_argument(key, type=Path)
    audit(**vars(p.parse_args()))
