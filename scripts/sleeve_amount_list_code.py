"""Source symbols for a sleeve class and amount, given possibly corrupted receiving geometry."""

import heapq
from bisect import bisect_right

from archived_sleeve_ratio import bounds


def amount_code(ratio, gather, bits):
    if not gather:
        return 0
    edges = bounds(bits, reserve_plain=True)
    return max(1, min((1 << bits) - 1, bisect_right(edges, ratio) - 1))


# Work in excess ratio (0 through 0.2).
OPERATIONS = {
    "same_revision": (1.0, 0.0),
    "half_excess": (0.5, 0.0),
    "half_headroom": (0.5, 0.1),
    "erased": (0.0, 0.0),
}


def candidates(measurement, bits, error):
    # A plain sleeve might have been enlarged arbitrarily by the redraft.
    possible = {0}
    y = measurement - 1
    for name, (scale, offset) in OPERATIONS.items():
        e = error[name] + 1e-10
        if scale == 0:
            if abs(y - offset) <= e:
                return set(range(1 << bits))
            continue
        lo = max(0, (y - offset - e) / scale)
        hi = min(0.20, (y - offset + e) / scale)
        if lo <= hi:
            possible.update(
                range(
                    amount_code(1 + lo, True, bits), 1 + amount_code(1 + hi, True, bits)
                )
            )
    return possible


def tag(code, bits, k, mode):
    if mode == "low":
        return code % (1 << k)
    if mode == "high":
        return code >> (bits - k)
    if mode == "semantic":
        return 0 if code == 0 else 1 + (code - 1) % ((1 << k) - 1)
    raise ValueError("Unknown tag encoding")


def send(value, bits, k, mode, possible):
    # Only the sender knows value. The receiver sees a tag and its candidate set.
    token = tag(value, bits, k, mode)
    bucket = [x for x in range(1 << bits) if tag(x, bits, k, mode) == token]
    hits = [x for x in bucket if x in possible]
    if len(bucket) == 1 or len(hits) == 1:
        return (bucket[0] if len(bucket) == 1 else hits[0]), 0, k
    # A request returns the fixed-length ordinal in the global tag bucket.
    # Sender and receiver need not share the received paper.
    ordinal = bucket.index(value)
    length = (len(bucket) - 1).bit_length()
    packet = format(ordinal, f"0{length}b")
    return bucket[int(packet, 2)], 1, k + len(packet)


def huffman(training, bits):
    freq = [1] * (1 << bits)
    for r, gather in training:
        freq[amount_code(r, gather, bits)] += 1
    tree = [(f, i, {i: ""}) for i, f in enumerate(freq)]
    heapq.heapify(tree)
    seq = len(tree)
    while len(tree) > 1:
        a, _, left = heapq.heappop(tree)
        b, _, right = heapq.heappop(tree)
        merged = {x: "0" + s for x, s in left.items()}
        merged.update({x: "1" + s for x, s in right.items()})
        heapq.heappush(tree, (a + b, seq, merged))
        seq += 1
    book = tree[0][2]
    if sum(2 ** -len(s) for s in book.values()) != 1 or any(
        u != v and v.startswith(u) for u in book.values() for v in book.values()
    ):
        raise ValueError("Incomplete or non-prefix static code")
    return book
