"""Seal plan competition and size-matched pairings using model outputs only."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

from experiments.structure import gather_proposal_coverage as choices
from experiments.structure import predict_learned_gather_count as feed

old = choices.old
model = choices.model
SPEC = Path("docs/plan-confidence.md")
STUDY = "plan_confidence"
MODES = ("size", "unrestricted", "gather_size", "gather_unrestricted")
ARCHIVES = {
    "degree_coverage/predict": choices.ARCHIVES["degree_coverage/predict"],
    "plans": feed.src.src.ARCHIVES["plans"],
    feed.src.STUDY: feed.ARCHIVE,
}


def share(costs):
    if (
        len(costs) != 4
        or not all(math.isfinite(v) for v in costs)
        or costs[0] > min(costs) + 1e-5
    ):
        raise ValueError("Expected four plans with minimum cost first")
    weights = [math.exp(min(costs) - v) for v in costs]
    return weights[0] / math.fsum(weights)


def match(rows, mode):
    if mode not in MODES:
        raise ValueError("Unknown matching mode")
    seen = set()
    strata = defaultdict(list)
    out = {}
    for r in rows:
        rank = r["rank"]
        if rank in seen:
            raise ValueError("Duplicate design")
        seen.add(rank)
        if mode.startswith("gather_") and r["size"][2] == 0:
            continue
        key = tuple(r["size"]) if mode.endswith("size") else ()
        strata[key].append((r["score"], rank))
        out[rank] = 0
    for members in strata.values():
        members.sort()
        for i in range(len(members) // 2):
            lo, l = members[i]
            hi, h = members[-1 - i]
            if lo < hi:
                out[l] = -h
                out[h] = l
    return out


def predict(items, sig):
    proposals, plan, p = items
    candidates = [r["candidate"] for r in proposals["outputs"]["original"]["items"]]
    first = candidates[0]["actions"]
    if first != plan["plans"]["joint"]["actions"] or p["input"][0] != sig[1]:
        raise ValueError("Different first plan")
    sizes, seams = old.shape(first)
    codes = p["decisions"]["original"]
    if len(seams) != len(codes):
        raise ValueError("Inconsistent gather addresses")
    costs = [v["fine"] for v in candidates]
    return {
        "score": share(costs),
        "costs": costs,
        "size": [len(sizes), len(seams), sum(bool(x) for x in codes)],
    }


def run(root, published):
    old.private(root)
    sources = [(root / k, old.bind(root / k, v)) for k, v in ARCHIVES.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "modules": [old.digest(Path(m.__file__)) for m in (old, model)],
        "helpers": model.signature(("score_anonymous_beam",)),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    # Matching depends on the entire cohort. Check scores on an eight-case prefix
    # first and store the cohort assignment only after all blind scores exist.
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in sources]
            items = [old.checked(p, idx, i) for p, idx in sources]
            rows.append({"rank": i, "input": sig, **predict(items, sig)})
        model.save(out, part, rows, published)
    paired = {mode: match(rows, mode) for mode in MODES}
    pairs = {
        "source": old.digest(out / "all/done.json"),
        "pairs": {
            mode: [d.get(i) for i in range(1, 501)] for mode, d in paired.items()
        },
    }
    if not published:
        old.record_json(out / "pairs.json", pairs)
    if old.read(out / "pairs.json") != pairs:
        raise ValueError("Changed pairings")
    print("pairs", old.digest(out / "pairs.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
