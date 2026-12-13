"""Best possible single gather ratio for identical serialized topology and donor direction."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from anonymous_pattern import CLOSE, OPEN, supervision
from audit_assignment_intent import normalized
from audit_stitch_novelty import records
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from probe_mate_length import curve
from seam_fragments import signature

from sewable.gen.train import target_of


def coverage(intervals):
    # All endpoints are included, so starts must precede ends in a tie.
    events = []
    for lo, hi in intervals:
        if not math.isfinite(lo + hi) or lo > hi:
            raise ValueError("Invalid request")
        events.extend(((lo, -1), (hi, 1)))
    best = level = 0
    for _, delta in sorted(events):
        level -= delta
        best = max(best, level)
    return best


def inspect(obj, rank):
    g, t, _, _, _, order, codes = supervision(obj)
    panels = {v["name"]: v for v in g["panels"]}
    roles = bytes(normalized(t[j], declaration(codes[j])[0]) for j in sorted(codes))
    if len(roles) != sum(OPEN <= a < CLOSE for a in t):
        raise ValueError("Missing role")
    for j, (a, b, _) in zip(order, g["stitches"], strict=True):
        code = codes[j]
        if not code or code[0] != "gather":
            continue
        _, side, r = code
        lengths = [float(curve(panels[k], i).length()) for k, i in (a, b)]
        d, c = lengths[side], lengths[1 - side]
        if d <= 0 or r <= 1 or not math.isfinite(d + c + r):
            raise ValueError("Invalid gather")
        key = (bytes(t), j, side)
        yield (
            key,
            roles,
            {
                "rank": rank,
                "donor": d,
                "receiver": c,
                "ratio": r,
                "consistent": abs(d / r - c) <= 3,
                "lo": 1 / r - 3 / d,
                "hi": 1 / r + 3 / d,
            },
        )


def stats(group, clean):
    total = ambiguous = multi = minimum = conflicts = eligible = active = 0
    members = set()
    for samples in group.values():
        data = [r for r in samples if not clean or r["consistent"]]
        if not data:
            continue
        n = len(data)
        active += 1
        total += n
        if n == 1:
            continue
        multi += 1
        eligible += n
        if len({r["rank"] for r in data}) != n:
            raise ValueError("Repeated design in one position")
        miss = n - coverage([(r["lo"], r["hi"]) for r in data])
        if miss:
            minimum += miss
            conflicts += 1
            ambiguous += n
            members.update(r["rank"] for r in data)
    return {
        "seams": total,
        "groups": active,
        "repeated": multi,
        "eligible": eligible,
        "conflicts": conflicts,
        "affected": ambiguous,
        "designs": len(members),
        "min_misses": minimum,
    }


def run(paired, out, small):
    meta = read(paired / "paired.json")
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "small": small,
            "helpers": signature(
                (
                    "anonymous_pattern",
                    "audit_assignment_intent",
                    "prepare_anonymous",
                    "probe_mate_length",
                )
            ),
            "paired": digest(paired / "paired.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    summaries = []
    files = {}
    ids = set()
    for split, limit in (
        ("train", 128 if small else 10000),
        ("val", 8 if small else 500),
    ):
        f = paired / f"program.{split}.jsonl"
        if digest(f) != meta[split]["program"]["sha256"]:
            raise ValueError("Changed input")
        plain = defaultdict(list)
        conditioned = defaultdict(list)
        n = 0
        for rank, v in enumerate(records(f), 1):
            if rank > limit:
                break
            if v["split"] != split or v["design_id"] in ids:
                raise ValueError("Design overlap")
            ids.add(v["design_id"])
            n += 1
            for key, roles, r in inspect(json.loads(target_of(v)), rank):
                plain[key].append(r)
                conditioned[key, roles].append(r)
        if n != limit:
            raise ValueError("Missing design")
        for name, group in (("topology", plain), ("roles", conditioned)):
            for clean in (False, True):
                fields = stats(group, clean)
                if (
                    split == "val"
                    and not clean
                    and not small
                    and fields["seams"] != 2592
                ):
                    raise ValueError("Changed reference set")
                summaries.append(
                    {
                        "support": split,
                        "n": n,
                        "method": name,
                        "clean": int(clean),
                        **fields,
                    }
                )
            # A private reproducible witness with two disjoint tolerance intervals.
            candidates = []
            for group_id, values in enumerate(group.values()):
                rows = [r for r in values if r["consistent"]]
                if len(rows) < 2:
                    continue
                a = min(rows, key=lambda r: r["hi"])
                b = max(rows, key=lambda r: r["lo"])
                if a["hi"] < b["lo"]:
                    candidates.append({"group": group_id, "a": a, "b": b})
            path = out / f"{split}_{name}.json"
            if len(candidates) != summaries[-1]["conflicts"]:
                raise ValueError("Interval witness mismatch")
            record_json(path, {"source": stamp, "pairs": candidates})
            files[path.name] = digest(path)
        print(split, n, flush=True)
    finish(out, "first" if small else "all", files, {"summary.csv": summaries})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
