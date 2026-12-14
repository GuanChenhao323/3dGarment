"""Recover only emitted geometry when a generated seam count exhausts all edge addresses."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice, zip_longest
from pathlib import Path

from decode_paired_development import checked_batch
from direct_gather_mode import finish
from predict_stitch_program import batches, digest, read, record_json
from seam_fragments import signature
from stitch_prefix import Prefix

from sewable.gen.stitch_program import ARMS, compact


def inventory(g):
    sizes = tuple(sorted((len(p["edges"]) for p in g["panels"]), reverse=True))
    if not sizes or min(sizes) < 2 or len(sizes) != g["meta"]["n_panels"]:
        raise ValueError("Invalid panel inventory")
    return sizes


def fit(path, n):
    counts = defaultdict(Counter)
    with path.open() as src:
        for line in islice(src, n):
            r = json.loads(line)
            g = json.loads(r["messages"][-1]["content"][0]["text"])
            if (
                r["split"] != "train"
                or not len(g["stitches"]) == g["meta"]["n_stitches"] > 0
            ):
                raise ValueError("Invalid training labels")
            counts[inventory(g)][len(g["stitches"])] += 1
    if sum(c.total() for c in counts.values()) != n:
        raise ValueError("Short training archive")
    return counts


def estimate(sizes, counts):
    best = None
    votes = Counter()
    for v, c in counts.items():
        gap = sum(abs(a - b) for a, b in zip_longest(sizes, v, fillvalue=0))
        if best is None or gap < best:
            best = gap
            votes.clear()
        if gap == best:
            votes.update(c)
    return min(votes, key=lambda n: (-votes[n], n)), best, votes.total()


def truncate(g, n):
    if not 0 < n <= len(g["stitches"]):
        raise ValueError("Cannot extend prefix")
    obj = {
        "meta": {**g["meta"], "n_stitches": n},
        "panels": g["panels"],
        "stitches": g["stitches"][:n],
    }
    text = compact(obj)
    state = Prefix("geometry")
    if not state.feed(text) or not state.done:
        raise ValueError("Invalid recovered geometry")
    return text


def recover(arm, raw, stat, counts):
    node = Prefix(arm)
    if (
        not node.feed(raw)
        or node.phase != stat["phase"]
        or node.done != stat["complete"]
    ):
        raise ValueError("Different decoded prefix")
    exhausted = bool(
        stat["dead_end"]
        and node.phase == "join"
        and not node.buffer
        and len(node.live) < 2
    )
    item = {
        "header": getattr(node, "stitches", None),
        "panels": getattr(node, "panels", None),
        "joins": node.joins,
        "complete": int(node.done),
        "exhausted": int(exhausted),
        "dead": int(stat["dead_end"]),
    }
    if not exhausted or not node.joins:
        return item
    if not raw.endswith(",") or node.joins >= node.stitches:
        raise ValueError("Unexpected exhaustion state")
    g = json.loads(raw[:-1] + "]}")
    sizes = inventory(g)
    if not (
        len(g["stitches"]) == node.joins == sum(sizes) // 2
        and node.stitches == g["meta"]["n_stitches"]
    ):
        raise ValueError("Inconsistent prefix capacity")
    n, gap, support = estimate(sizes, counts)
    item.update(
        estimate=n,
        gap=gap,
        support=support,
        capacity=truncate(g, node.joins),
        vote=truncate(g, min(n, node.joins)),
    )
    return item


def run(study, fits, pred, out, stage):
    first = stage != "all"
    manifest = read(pred / "inputs.json")
    spec = read(pred / "plan.json")
    d = study / "paired"
    path = d / "geometry.train.jsonl"
    train = read(d / "paired.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and spec["n"] == len(manifest["cases"]) == 500
        and manifest["split"] == "val"
        and spec["batch"] == 8
        and spec["fit"] == digest(fits / "preflight.json")
        and spec["inputs"] == digest(pred / "inputs.json")
        and read(fits / "preflight.json")["inputs"] == digest(d / "paired.json")
        and train["train"]["geometry"]["sha256"] == digest(path)
        and spec["script"]
        == digest(Path(__file__).with_name("decode_paired_development.py"))
        and spec["helpers"] == signature(spec["helpers"])
    ):
        raise ValueError("Wrong development or training inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": digest(pred / "plan.json"),
            "train": digest(path),
            "helpers": signature(
                ("stitch_prefix", "predict_stitch_program", "decode_paired_development")
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if stage != "small" and read(out / "small/done.json")["source"] != stamp:
        raise ValueError("No pilot")
    prev = None if first else read(out / "first/done.json")
    counts = fit(path, 128 if stage == "small" else 10000)
    output = {}
    for arm in ARMS:
        meta = read(pred / arm / "protocol.json")
        if (
            meta["arm"] != arm
            or meta["weights"] != read(fits / (arm + ".json"))["weights"]
            or any(meta[k] != v for k, v in spec.items())
        ):
            raise ValueError("Changed generator")
        totals = Counter()
        for group in batches(manifest["cases"][: 8 if first else 500], 8):
            i = group[0]["rank"]
            name = f"batch_{i:04d}.json"
            source = pred / arm / name
            rec = read(source)
            checked_batch(group, arm, rec)
            key = ("small_" if stage == "small" else "") + arm + "_" + name
            dest = out / key
            if prev and i == 1:
                if digest(dest) != prev["files"][key] or read(dest)["input"] != digest(
                    source
                ):
                    raise ValueError("Changed first prefix")
                items = read(dest)["items"]
            else:
                items = [
                    recover(arm, r, s, counts)
                    for r, s in zip(rec["raw"], rec["diagnostics"], strict=True)
                ]
                record_json(
                    dest,
                    {
                        "source": stamp,
                        "arm": arm,
                        "rank": i,
                        "input": digest(source),
                        "items": items,
                    },
                )
            output[key] = digest(dest)
            totals.update(
                {k: sum(x[k] for x in items) for k in ("complete", "dead", "exhausted")}
            )
        print(arm, dict(totals))
    finish(out, stage, output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "fits", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("stage", choices=("small", "first", "all"))
    run(**vars(ap.parse_args()))
