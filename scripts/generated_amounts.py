"""Exchange complete amount vectors without changing generated seam addresses or donors."""

from collections import defaultdict
from math import exp
from statistics import median

from action_lookup import addresses


def pair(a, b):
    return tuple(sorted((tuple(a), tuple(b))))


def group(stream, ops, rank):
    donors = tuple((tuple(o[1]), tuple(o[2])) for o in ops if o[0] == "gather")
    if not donors:
        return (None, rank)
    if stream is None or len(set(donors)) != len(donors):
        raise ValueError("Invalid transfer key")
    return stream, donors


def exchange(ops, source):
    result = []
    for a, b in zip(ops, source, strict=True):
        if pair(*a[1:3]) != pair(*b[1:3]) or a[0] != b[0]:
            raise ValueError("Wrong transfer address")
        if a[0] == "seam_equal":
            result.append(a)
        elif a[0] == "gather" and tuple(a[1]) == tuple(b[1]):
            result.append([*a[:3], b[3]])
        else:
            raise ValueError("Changed donor")
    return result


def fit(rows):
    buckets = defaultdict(list)
    for t, y in rows:
        key, _, slots = addresses(t)
        for pos, side, ctx in slots:
            k, value = y[pos]
            if k in (3, 4):
                donor = (int(k) - 3) ^ side
                for u in ((key, pos, donor), (ctx, donor), ()):
                    buckets[u].append(float(value))
    if not buckets[()]:
        raise ValueError("No training ratios")
    return {k: max(1.1, min(3.0, exp(median(v)))) for k, v in buckets.items()}


def prior(t, ops, table):
    key, stitches, slots = addresses(t)
    info = {
        pair(a, b): (a, pos, side, ctx)
        for (a, b, _), (pos, side, ctx) in zip(stitches, slots, strict=True)
    }
    result = []
    hits = [0, 0, 0]
    for o in ops:
        a, pos, side, ctx = info[pair(*o[1:3])]
        if o[0] == "seam_equal":
            result.append(o)
            continue
        donor = int(tuple(o[1]) != tuple(a)) ^ side
        for i, k in enumerate(((key, pos, donor), (ctx, donor), ())):
            if k in table:
                result.append([*o[:3], table[k]])
                hits[i] += 1
                break
    return result, hits
