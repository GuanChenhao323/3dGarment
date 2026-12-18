"""Count training numbers by type and progressively more specific directed addresses."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_stitch_novelty import records
from compare_visible_repairs import pair
from fit_stitch_address_table import config
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

PLAN = Path("docs/program-training-numbers.md")


def addresses(g, ops):
    sizes = {p["name"]: len(p["edges"]) for p in g["panels"]}
    flips = {pair(*s[:2]): s[2] for s in g["stitches"]}
    if len(flips) != len(ops):
        raise ValueError("Address mismatch")
    for op in ops:
        if op[0] == "seam_equal":
            continue
        t, a, b, v = op
        key = pair(a, b)
        parts = [t, a, b, flips[key]]
        yield (
            compact(key),
            v,
            {
                "exact": compact([*parts, sizes[a[0]], sizes[b[0]]]),
                "named": compact(parts),
                "kind": t,
            },
        )


def ranking(values):
    return [[x, n] for x, n in sorted(values.items(), key=lambda z: (-z[1], z[0]))]


def stamp(data):
    return {
        "plan": digest(PLAN),
        "code": digest(Path(__file__)),
        "training": config(data),
        "helpers": signature(
            (
                "fit_stitch_address_table",
                "compare_visible_repairs",
                "audit_stitch_novelty",
            )
        ),
        "codec": digest(Path("sewable/gen/stitch_program.py")),
    }


def run(data, root, first):
    out = root / "number_fit"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private output only")
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp(data))
    source = digest(out / "protocol.json")
    counts = defaultdict(Counter)
    total = 0
    numeric = 0
    n = 128 if first else 10000

    def save(part, i):
        folder = out / part
        folder.mkdir(exist_ok=True)
        record_json(
            folder / "values.json", {k: ranking(v) for k, v in sorted(counts.items())}
        )
        record_json(
            folder / "done.json",
            {
                "source": source,
                "n": i,
                "total": total,
                "numeric": numeric,
                "digest": digest(folder / "values.json"),
            },
        )
        print(part, i, total, numeric, len(counts))

    for i, row in enumerate(records(data / "program.train.jsonl"), 1):
        if row["split"] != "train":
            raise ValueError("Wrong split")
        obj = json.loads(target_of(row))
        codes = obj.pop("relations")
        ops = expand(obj, codes)
        total += len(ops)
        for _, v, keys in addresses(obj, ops):
            numeric += 1
            for k in keys.values():
                counts[k][v] += 1
        if i == 128:
            if not first and not (out / "first/done.json").is_file():
                raise ValueError("Missing pilot")
            save("first", i)
            if first:
                break
    if i != n or sum(sum(c.values()) for c in counts.values()) != 3 * numeric:
        raise ValueError("Lost observations")
    if not first:
        save("all", n)


def load(data, root):
    out = root / "number_fit"
    meta = read(out / "all/done.json")
    if (
        read(out / "protocol.json") != stamp(data)
        or meta["source"] != digest(out / "protocol.json")
        or meta["n"] != 10000
        or meta["digest"] != digest(out / "all/values.json")
    ):
        raise ValueError("Changed fit")
    return read(out / "all/values.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
