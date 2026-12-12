"""Learn recurrent directed gather bindings, then estimate one inverse factor per clique."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from audit_seam_reach import ARCHIVE, PILOT
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from probe_mate_length import observations

from sewable.gen.schema import text_to_pattern
from sewable.gen.train import target_of

SUPPORT = 8
RATE = 0.8
DISTINCT = 3
MODES = (
    "image",
    "self",
    "all_peers",
    "geometry_peers",
    "program_peers",
    "geometry_shared",
    "program_shared",
)


def role(op):
    return tuple(op[1]), tuple(op[2])


def examples(obj):
    groups = {"geometry": [], "program": []}
    for x, y in observations(obj):
        a, b = (x.first, x.i), (x.second, x.j)
        la, lb = x.length, y.length
        if min(la, lb) > 0 and max(la, lb) / min(la, lb) >= 1.1:
            refs = (a, b) if la > lb else (b, a)
            groups["geometry"].append((refs, max(la, lb) / min(la, lb), min(la, lb)))
        if y.kind == "gather":
            refs = (a, b) if y.first_long else (b, a)
            groups["program"].append((refs, y.factor, None))
    return groups


def fit(rows):
    counts = defaultdict(Counter)
    distinct = defaultdict(set)
    for obj in rows:
        for mode, group in examples(obj).items():
            for (a, r, l), (b, t, m) in combinations(sorted(group), 2):
                key = (mode, a, b)
                counts[key]["both"] += 1
                # Both measured ratios must explain the other seam to within 3 mm.
                agrees = (
                    r == t
                    if mode == "program"
                    else max(abs(r / t - 1) * l, abs(t / r - 1) * m) <= 3
                )
                if agrees:
                    counts[key]["same"] += 1
                    if len(distinct[key]) < DISTINCT:
                        distinct[key].add(round(r, 3))
    links = {k: set() for k in ("geometry", "program")}
    for key, c in counts.items():
        mode, a, b = key
        if (
            c["both"] >= SUPPORT
            and c["same"] >= RATE * c["both"]
            and len(distinct[key]) >= DISTINCT
        ):
            links[mode].add((a, b))
    return links


def estimate(lengths, prior):
    """Minimize sum |La/r - Lb| over r>=1.1. Inverse r is a weighted median."""
    rows = sorted(
        (b / a, a) for a, b in lengths if min(a, b) > 0 and math.isfinite(a + b)
    )
    if not rows:
        return prior
    half = sum(w for _, w in rows) / 2
    total = 0.0
    for i, (z, w) in enumerate(rows):
        total += w
        if total >= half:
            if total == half and i + 1 < len(rows):
                z = min(max(z, 1 / prior), rows[i + 1][0])
            return max(1.1, 1 / z)
    raise ValueError("Invalid median")


def groups(keys, links):
    # Complete linkage prevents two unrelated endpoints being joined by a path.
    result = []
    for k in sorted(keys):
        for g in result:
            if all((v, k) in links and set(v).isdisjoint(k) for v in g):
                g.append(k)
                break
        else:
            result.append([k])
    return result


def update(ops, lengths, links, mode):
    if mode not in MODES:
        raise ValueError("Bad intervention")
    base = {role(op): op[3] for op in ops if op[0] == "gather"}
    if len(base) != sum(op[0] == "gather" for op in ops):
        raise ValueError("Repeated gather")
    vals = dict(base)
    if mode == "self":
        for k, v in base.items():
            vals[k] = estimate([lengths[k]], v)
    elif mode.endswith("_peers"):
        kind = mode.split("_")[0]
        for k, v in base.items():
            peers = [
                lengths[z]
                for z in sorted(base)
                if set(k).isdisjoint(z)
                and (kind == "all" or tuple(sorted((k, z))) in links[kind])
            ]
            vals[k] = estimate(peers, v)
    elif mode.endswith("_shared"):
        for group in groups(base, links[mode.split("_")[0]]):
            if len(group) < 2:
                continue
            prior = math.exp(sum(math.log(base[k]) for k in group) / len(group))
            r = estimate([lengths[k] for k in group], prior)
            for k in group:
                vals[k] = r
    return [[*op[:3], vals[role(op)]] if op[0] == "gather" else op for op in ops]


def run(root, paired, predictions, out, pilot):
    cfg = read(paired / "paired.json")
    train = paired / "program.train.jsonl"
    source = root / "pilot4b/geomonly/raw.jsonl"
    meta = read(predictions / "protocol.json")
    if (
        cfg["smoke"]
        or digest(train) != cfg["train"]["program"]["sha256"]
        or digest(source) != ARCHIVE
        or meta["pilot"]
        or meta["archive"] != ARCHIVE
        or meta["predictions"] != digest(predictions / "predictions.json")
    ):
        raise ValueError("Changed inputs")
    raw = list(records(source))
    plans = read(predictions / "predictions.json")
    if len(raw) != 453 or [r["rank"] for r in plans] != list(range(1, 454)):
        raise ValueError("Wrong cohorts")
    ids = set()

    def stream():
        for record in records(train):
            if record["split"] != "train" or record["design_id"] in ids:
                raise ValueError("Invalid training split")
            ids.add(record["design_id"])
            yield json.loads(target_of(record))
            if pilot and len(ids) == 128:
                break

    links = fit(stream())
    if len(ids) != (128 if pilot else 10000):
        raise ValueError("Invalid size")
    result = []
    changes = Counter()
    for i, (x, r) in enumerate(zip(raw, plans, strict=True), 1):
        if pilot and i not in PILOT:
            continue
        p = text_to_pattern(x["text"])[0]
        ops = r["visual_program"]
        if not p.meta["rejected"] and sorted(pair(s.a, s.b) for s in p.stitches) != [
            pair(*op[1:3]) for op in ops
        ]:
            raise ValueError("Reconnected")
        lengths = {
            role(op): tuple(p.edge(k).length() for k in role(op))
            for op in ops
            if op[0] == "gather"
        }
        row = {"rank": i}
        for mode in MODES:
            trial = update(ops, lengths, links, mode)
            if any(
                a[:3] != b[:3] or (a[0] != "gather" and a != b)
                for a, b in zip(ops, trial, strict=True)
            ):
                raise ValueError("Only gather amounts may vary")
            changes[mode] += sum(a != b for a, b in zip(ops, trial, strict=True))
            row[mode] = trial
        result.append(row)
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "links.json",
        {k: json.loads(json.dumps(sorted(v))) for k, v in links.items()},
    )
    record_json(out / "plans.json", result)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "train": digest(train),
            "pilot": pilot,
            "predictions": meta["predictions"],
            "archive": ARCHIVE,
            "plans": digest(out / "plans.json"),
            "links": digest(out / "links.json"),
            "thresholds": [SUPPORT, RATE, DISTINCT],
            "changes": dict(changes),
        },
    )
    print({k: len(v) for k, v in links.items()}, changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "predictions", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
