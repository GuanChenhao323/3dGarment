"""Locate the first incomplete JSON field of a sealed edge-program validation batch."""

import argparse
import json
import re
from pathlib import Path

from edge_program import ARMS, ORDERS, compile_text, fields
from evaluate_edge_ablation import protocol, verify_batch
from predict_stitch_program import batches, digest, read, record_json
from score_stitch_program import ERRORS
from summarize_visual_mates import write


def skip(text, pos):
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def prefix(text):
    pos = skip(text, 0)
    if text[pos : pos + 1] != "[":
        return 0, 0
    dec = json.JSONDecoder()
    items = []
    pos = skip(text, pos + 1)
    while pos < len(text):
        try:
            val, pos = dec.raw_decode(text, pos)
        except ERRORS:
            break
        pos = skip(text, pos)
        if pos >= len(text) or text[pos] not in ",]":
            break
        items.append(json.dumps(val, sort_keys=True))
        if text[pos] == "]":
            break
        pos = skip(text, pos + 1)
    return len(items), len(set(items))


def locate(text, order, arm):
    dec = json.JSONDecoder()
    result = {
        "valid_json": 0,
        "compiled": 0,
        "near_end": 0,
        "names": 0,
        "links": 0,
        "shapes": 0,
        "items": 0,
        "unique": 0,
    }
    try:
        json.loads(text)
        result["valid_json"] = 1
        compile_text(text, arm, order)
        result["compiled"] = 1
    except ERRORS as exc:
        if isinstance(exc, json.JSONDecodeError) and not result["valid_json"]:
            result["near_end"] = int(len(text) - exc.pos <= 5)
    pos = skip(text, 0)
    for j, k in enumerate(("names", *fields(order))):
        sep = r"\{" if j == 0 else ","
        match = re.compile(sep + r'\s*"' + k + r'"\s*:\s*').match(text, pos)
        if not match:
            return result
        try:
            value, end = dec.raw_decode(text, match.end())
        except ERRORS:
            result["items"], result["unique"] = prefix(text[match.end() :])
            return result
        if not isinstance(value, list):
            return result
        result[k] = 1
        pos = skip(text, end)
    return result


def run(root, inputs, order, arm, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    folder = root / "validation8" / order / arm
    meta = read(folder / "protocol.json")
    if (
        meta != protocol(root / "smoke", inputs, order, arm)
        or len(read(inputs)["cases"]) != 8
    ):
        raise ValueError("Unsealed adapter")
    rows = []
    stamps = []
    for group in batches(read(inputs)["cases"], meta["batch"]):
        path = folder / f"batch_{group[0]['rank']:04d}.json"
        data = read(path)
        verify_batch(group, data)
        stamps.append(digest(path))
        rows.extend(locate(text, order, arm) for text in data["texts"])
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(folder / "protocol.json"),
            "code": digest(Path(__file__)),
            "inputs": stamps,
            "rows": rows,
        },
    )
    sums = {k: sum(v[k] for v in rows) for k in rows[0]}
    write(out / "summary.csv", [dict(order=order, arm=arm, n=len(rows), **sums)])
    print("complete", len(rows), sums, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("order", choices=ORDERS)
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("out", type=Path)
    run(**vars(ap.parse_args()))
