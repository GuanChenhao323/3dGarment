"""CPU-only tokenizer calibration, separate from predictions. No image inference."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from continue_generated_geometry import CAP, encode, prefix, start
from predict_stitch_program import digest, read

from sewable.gen.stitch_program import compact
from sewable.gen.train import load_config, load_processor, target_of

CODES = (("plain", 0), ("gather", ["gather", 0, 1.2]), ("ease", ["ease", 1, 0.05]))


def audit(tok, stream):
    for geom, program in stream:
        t = prefix(geom)
        if not t or not program.startswith(t):
            raise ValueError("Changed drawing")
        front = encode(tok, t)
        # Compare the actual program and three synthetic first-instruction alternatives.
        node = start(t)
        codes = json.loads(program)["relations"]
        if (
            not node.feed(program[len(t) :])
            or not node.done
            or len(codes) != node.rules
        ):
            raise ValueError("Not a valid suffix")
        naive = t + '":['
        ids = encode(tok, naive)
        for name, code in (("target", None), *CODES):
            text = (
                program
                if code is None
                else t + '":' + compact([code, *codes[1:]]) + "}"
            )
            full = encode(tok, text)
            exact = full[: len(front)] == front
            suffix = tok.decode(full[len(front) :], clean_up_tokenization_spaces=False)
            state = start(t)
            if (
                not exact
                or t + suffix != text
                or not state.feed(suffix)
                or not state.done
            ):
                raise ValueError("Splice failed")
            yield name, len(front), len(full), int(full[: len(ids)] != ids)


def totals(records):
    values = {}
    for k, b, total, changed in records:
        acc = values.setdefault(
            k,
            Counter(
                n=0, naive_changed=0, word_changed=0, over=0, max_prefix=0, max_total=0
            ),
        )
        acc.update(n=1, naive_changed=changed, over=int(total > CAP))
        acc["max_prefix"] = max(acc["max_prefix"], b)
        acc["max_total"] = max(acc["max_total"], total)
    return [{"first": k, **v} for k, v in values.items()]


def study(root, n):
    cfg = read(root / "paired.json")
    records = []
    for arm in ("geometry", "program"):
        path = root / f"{arm}.val.jsonl"
        if (
            digest(path) != cfg["val"][arm]["sha256"]
            or cfg["sizes"]["val"] != 500
            or cfg["smoke"]
        ):
            raise ValueError("Wrong cohort")
        with path.open() as f:
            rows = [json.loads(line) for i, line in enumerate(f) if i < n]
        if len(rows) != n or any(r["split"] != "val" for r in rows):
            raise ValueError("Incomplete validation")
        records.append(rows)
    if any(a["garment_id"] != b["garment_id"] for a, b in zip(*records, strict=True)):
        raise ValueError("Unpaired inputs")
    tok = load_processor(load_config(root / "program.json")).tokenizer
    return totals(
        audit(
            tok, ((target_of(a), target_of(b)) for a, b in zip(*records, strict=True))
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--n", type=int, choices=(8, 500), default=8)
    args = ap.parse_args()
    table = study(args.root, args.n)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
