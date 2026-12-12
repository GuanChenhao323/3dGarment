"""Learn which completed seam can supply the multiplier of a later edge. Prefix geometry only."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from probe_mate_length import fit, observations, predict, run
from project_mate_length import metrics

MIN_COUNT = 8
MIN_RATE = 0.8
METHODS = ("direct", "geometric", "shared")


def events(obj):
    """No current-panel geometry enters a donor. Commit completed pairs as a batch."""
    rank = {p["name"]: i for i, p in enumerate(obj["panels"])}
    ordered = sorted(observations(obj), key=lambda t: rank[t[0].second])
    past = []
    for _, g in groupby(ordered, key=lambda t: t[0].second):
        batch = list(g)
        for x, y in batch:
            yield x, y, tuple(past)
        for x, y in batch:
            small = min(x.length, y.length)
            if small <= 0:
                continue
            factor = max(x.length, y.length) / small
            if factor >= 1.1:
                past.append((x[:4], factor, y))


def train(source, stats):
    # Two heads have the same training pairs. One checks measured length,
    # the other checks equality of directed program factors.
    counts = defaultdict(Counter)

    def observe():
        for obj in source:
            for x, y, past in events(obj):
                for role, factor, z in past:
                    c = counts[x[:4], role]
                    c["n"] += 1
                    if (
                        min(x.length, y.length) > 0
                        and max(x.length, y.length) / min(x.length, y.length) >= 1.1
                    ):
                        sign = -1 if x.length > y.length else 1
                        if abs(x.length * factor**sign - y.length) <= 3:
                            c["geometric", sign] += 1
                    if z.kind == y.kind == "gather" and y.factor == z.factor:
                        c["shared", -1 if y.first_long else 1] += 1
            yield obj

    base = fit(observe(), stats)
    links = {}
    for pair, c in counts.items():
        if c["n"] < MIN_COUNT:
            continue
        for m in METHODS[1:]:
            for sign in (-1, 1):
                if c[m, sign] >= MIN_RATE * c["n"]:
                    links[m, pair] = sign
                    stats[m + "_links"] += 1
    return base, links


def forecast(model, x, visible):
    base, links = model
    prior = predict(base, x)[0]["direct"]
    predictions = {"direct": prior}
    active = {}
    for m in METHODS[1:]:
        votes = [
            factor ** links[m, (x[:4], role)]
            for role, factor in visible
            if (m, (x[:4], role)) in links
        ]
        active[m] = int(bool(votes))
        predictions[m] = x.length * median(votes) if votes else prior
    return predictions, active


def evaluate(model, obj):
    stats = defaultdict(Counter)
    for x, y, past in events(obj):
        predictions, active = forecast(
            model, x, [(role, factor) for role, factor, _ in past]
        )
        scores = {m: metrics(x.length, value, y) for m, value in predictions.items()}
        result = {"n": 1, "has_history": int(bool(past))}
        for m, d in scores.items():
            result[m + "_used"] = active.get(m, 0)
            result.update({m + "_" + k: v for k, v in d.items()})
            delta = d["both"] - scores["direct"]["both"]
            result[m + "_fix"] = int(delta > 0)
            result[m + "_harm"] = int(delta < 0)
        for group in ("all", y.kind):
            stats[group].update(result)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.paired, a.out, evaluator=evaluate, implementation=__file__, trainer=train)
