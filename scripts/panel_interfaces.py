"""Move contiguous panels without binding unrelated seams that pass through the cut."""

from collections import defaultdict
from dataclasses import dataclass

from anonymous_pattern import CLOSE, END, FREE, LIMIT, MAX_LIVE, NEXT, OPEN, context

WIDTH = 5
CAP = 64
HOSTS = 8
MODES = ("locked", "local")


@dataclass(frozen=True)
class Piece:
    lo: int
    hi: int
    i: int
    j: int
    start: tuple
    end: tuple
    incoming: tuple
    outgoing: tuple
    external: tuple
    word: bytes
    norm: bytes
    peak: int

    def key(self, mode):
        # The first and last panels can only be replaced by the same kind of boundary.
        common = (self.i == 0, self.word[-1] == END, self.incoming, self.outgoing)
        if mode == "local":
            return common
        if mode != "locked":
            raise ValueError("Unknown interface")
        return (
            *common,
            self.i,
            self.j,
            self.start,
            self.end,
            tuple(k for _, k, _ in self.external),
        )


def canonical(tokens):
    """Retain flip parity while ignoring which endpoint was stored first."""
    return [OPEN + (k - OPEN) % 2 if OPEN <= k < CLOSE else k for k in tokens]


def pieces(tokens):
    context(tokens)
    raw = bytes(tokens)
    clean = bytes(canonical(raw))
    bounds = [0] + [i + 1 for i, t in enumerate(raw) if t in (END, NEXT)]
    live = []
    for i, lo in enumerate(bounds[:-1]):
        start = tuple(live)
        outer = list(live)
        local = []
        external = []
        incoming = []
        peak = 0
        for j in range(i + 1, min(len(bounds), i + WIDTH + 1)):
            hi = bounds[j]
            for pos in range(bounds[j - 1], hi - 1):
                t = clean[pos]
                if t >= CLOSE:
                    k = t - CLOSE
                    if k < len(local):
                        local.pop(-1 - k)
                    else:
                        rank = k - len(local)
                        incoming.append(outer.pop(-1 - rank))
                        external.append((pos - lo, rank, len(local)))
                elif t >= OPEN:
                    local.append(t - OPEN)
                    peak = max(peak, len(local) + len(outer) - len(start))
                elif t != FREE:
                    raise ValueError("Unexpected symbol")
            if j == i + 1:
                live = outer + local
            if not incoming and not local:
                continue
            # Internal relative pointers are already local. Use a sentinel for external ones.
            norm = bytearray(clean[lo:hi])
            for slot, _, _ in external:
                norm[slot] = 0
            yield Piece(
                lo,
                hi,
                i,
                j,
                start,
                tuple(outer + local),
                tuple(incoming),
                tuple(local),
                tuple(external),
                raw[lo:hi],
                bytes(norm),
                peak,
            )


def replace(host, p, q, mode):
    if p.key(mode) != q.key(mode) or host[p.lo : p.hi] != p.word:
        raise ValueError("Incompatible interfaces")
    word = bytearray(q.word)
    for (_, rank, _), (slot, _, inside) in zip(p.external, q.external, strict=True):
        word[slot] = CLOSE + rank + inside
    return host[: p.lo] + bytes(word) + host[p.hi :]


def proposals(paths):
    # One vote per distinct source serialization and candidate fragment.
    inputs = []
    old = set()
    indexes = {m: defaultdict(dict) for m in MODES}
    for r, t in enumerate(paths):
        norm = bytes(canonical(t))
        if norm in old:
            continue
        old.add(norm)
        w = (1 + (len(old) - 1) / 8) ** -2
        parts = list(pieces(t))
        if len(inputs) < HOSTS:
            inputs.append((r, bytes(t), w, parts))
        for mode in MODES:
            seen = set()
            for piece in parts:
                key = piece.key(mode)
                token = (key, piece.norm)
                if token in seen:
                    continue
                seen.add(token)
                bank = indexes[mode][key]
                if piece.norm not in bank:
                    bank[piece.norm] = [0.0, r, piece]
                bank[piece.norm][0] += w
    result = {}
    for mode in MODES:
        possible = []
        for r, host, weight, parts in inputs:
            for p in parts:
                for vote, s, q in indexes[mode][p.key(mode)].values():
                    if (
                        p.norm == q.norm
                        or len(host) + len(q.word) - len(p.word) > LIMIT
                    ):
                        continue
                    if len(p.start) + q.peak > MAX_LIVE:
                        continue
                    possible.append(
                        (weight * vote, r, p.i, p.j, s, q.i, q.j, host, p, q)
                    )
        seen = set(old)
        out = []
        for w, r, i, j, s, u, v, host, p, q in sorted(
            possible, key=lambda a: (-a[0], *a[1:7])
        ):
            x = replace(host, p, q, mode)
            k = bytes(canonical(x))
            if k in seen:
                continue
            context(x)
            seen.add(k)
            out.append(
                {"actions": list(x), "host": [r, i, j], "donor": [s, u, v], "vote": w}
            )
            if len(out) == CAP:
                break
        result[mode] = out
    return result
