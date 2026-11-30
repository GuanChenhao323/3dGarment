"""Allocate leftover import bits to directed length ratios next to editable panels."""

import math

from test_frozen_seam_memory import mark, nearest_cell, signed_factor

from sewable.core.constraints import GATHER_MIN


def subset_bits(n, k):
    return (math.comb(n, k) - 1).bit_length()


def encode_subset(indices):
    return sum(math.comb(pos, j) for j, pos in enumerate(sorted(indices), 1))


def decode_subset(n, k, code):
    if not 0 <= code < math.comb(n, k):
        raise ValueError("Invalid subset record")
    found = []
    for j in range(k, 0, -1):
        n -= 1
        while math.comb(n, j) > code:
            n -= 1
        found.append(n)
        code -= math.comb(n, j)
    return sorted(found)


def eligible_addresses(addresses, marks):
    return sorted(k for k in addresses if any(marks.get(p, False) for p, _ in k))


def encode(source_lengths, keys, marks, budget, policy):
    """Only the encoder sees the source lengths. All locator bits travel in the payload."""
    eligible = eligible_addresses(keys, marks)
    n = len(eligible)
    k = min(n, budget // 3)
    locator = 0
    if policy == "all":
        eligible = sorted(keys)
        k = len(eligible)
    elif policy == "adaptive":
        k = max(i for i in range(k + 1) if 3 * i + subset_bits(n, i) <= budget)

        def priority(i):
            a, b = source_lengths[eligible[i]]
            return (abs(a - b) > 3, abs(math.log2(a / b)) if min(a, b) > 0 else 0, -i)

        positions = sorted(sorted(range(n), key=priority, reverse=True)[:k])
        locator = encode_subset(positions)
        eligible = [eligible[i] for i in positions]
    bits = subset_bits(n, k) if policy == "adaptive" else 0
    payload = locator
    for key in eligible[:k]:
        a, b = source_lengths[key]
        payload = payload * 8 + mark(math.log2(a / b) if min(a, b) > 0 else None)
    return payload, bits + 3 * k


def decode(keys, marks, budget, policy, payload):
    eligible = eligible_addresses(keys, marks)
    n = len(eligible)
    k = min(n, budget // 3)
    if policy == "adaptive":
        k = max(i for i in range(k + 1) if 3 * i + subset_bits(n, i) <= budget)
    elif policy == "all":
        eligible = sorted(keys)
        k = len(eligible)
    records = [(payload >> (3 * i)) % 8 for i in reversed(range(k))]
    locator = payload >> (3 * k)
    if policy == "adaptive":
        eligible = [eligible[i] for i in decode_subset(n, k, locator)]
    elif locator:
        raise ValueError("Spurious locator")
    return dict(zip(eligible[:k], records, strict=True))


def refine(pattern, keys, model, records, geometry):
    labels = {} if geometry else dict(model)
    for key in keys:
        if geometry:
            labels[key] = [["seam_equal", *key]]
        if key not in records or records[key] == 7:
            continue
        if geometry:
            a, b = (pattern.edge(ref).length() for ref in key)
            if min(a, b) <= 0:
                continue
            seed = math.log2(a / b)
        else:
            ops = labels.get(key, [])
            seed = signed_factor(key, ops[0]) if len(ops) == 1 else None
            if seed is None:
                continue
        z = nearest_cell(seed, records[key])
        if geometry:
            sides = key if z >= 0 else key[::-1]
            labels[key] = (
                [["gather", *sides, 2 ** abs(z)]]
                if abs(z) >= math.log2(1 + GATHER_MIN)
                else [["seam_equal", *key]]
            )
        else:
            direction = 1 if tuple(labels[key][0][1]) == key[0] else -1
            if z * direction >= math.log2(1 + GATHER_MIN):
                labels[key] = [[*labels[key][0][:3], 2 ** (z * direction)]]
    return labels
