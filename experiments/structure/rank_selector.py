"""Score whole retrieved sets of boundary masks relative to the source."""

from collections import defaultdict
from math import fsum

POLICIES = ("common", "separate", "subset", "shift")


def select(masks, offers, score, shift):
    def candidate(proposals, weight):
        best, top = {}, 0.0
        for proposal in proposals:
            value = fsum(
                weight(p, v) - weight(p, masks[p]) for p, (v, _) in proposal.items()
            )
            if value > top:
                best, top = proposal, value
        return best

    whole = [
        {p: (m, i) for p, m in sorted(offers[i].items()) if masks[p] != m}
        for i in sorted(offers)
    ]
    partial = [
        {
            p: entry
            for p, entry in prop.items()
            if score(p, entry[0]) > score(p, masks[p])
        }
        for prop in whole
    ]
    by_slot = defaultdict(list)
    for prop in partial:
        for p, entry in prop.items():
            by_slot[p].append({p: entry})
    ind = {}
    for group in by_slot.values():
        ind.update(candidate(group, score))
    return {
        "common": candidate(whole, score),
        "separate": ind,
        "subset": candidate(partial, score),
        "shift": candidate(whole, shift),
    }


def indices(meta):
    result = {}
    col = 0
    for k, opts in zip(meta["keys"], meta["vocab"], strict=True):
        for v in opts:
            if len(k) == 1 and v:
                key = (k[0], (len(v), tuple(j for j, t in enumerate(v) if t)))
                if key in result:
                    raise ValueError("Repeated mask")
                result[key] = col
            col += 1
    return result, col
