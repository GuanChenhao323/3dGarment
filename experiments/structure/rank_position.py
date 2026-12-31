"""Predict free edge positions around a fixed sequence of stitches."""

from collections import Counter

POLICIES = ("image", "partner", "role", "mode", "shift")


def words(parsed, operations):
    masks, links = parsed
    out = {p: [None] * len(row) for p, (_, row) in masks.items() if row}
    for (a, b, flip), op in zip(links, operations, strict=True):
        for side, ((p, j), mate) in enumerate(((a, b), (b, a))):
            if op:
                kind, donor, _ = op
                if kind not in ("ease", "gather") or donor not in (0, 1):
                    raise ValueError("Unknown command")
                role = (1 if kind == "ease" else 3) + int(side != donor)
            else:
                role = 0
            if out[p][j] is not None:
                raise ValueError("Reused rank")
            out[p][j] = ((*mate, flip), role)
    return {p: tuple(zip(*entries, strict=True)) for p, entries in out.items()}


def near(pool, ranking):
    ids, data = pool
    return [data[j] for j in ranking[ids].argsort(kind="stable")[:16]]


def subset(records, word, channel):
    def diff(r):
        return sum(a != b for a, b in zip(word[channel], r[2][channel], strict=True))

    counts = list(map(diff, records))
    best = min(counts)
    return [r for r, n in zip(records, counts, strict=True) if n == best]


def choose(rows, base):
    if not rows:
        return base, None
    t = Counter(r[1][1] for r in rows).most_common(1)[0][0]
    if t == base[1]:
        return base, None
    n = Counter(r[1][0] for r in rows if r[1][1] == t).most_common(1)[0][0]
    winner = (n, t)
    return winner, next(r[0] for r in rows if r[1] == winner)


def predict(rows, shifted, base, word, mode):
    if word[0] != mode[0]:
        raise ValueError("Mode changed a partner")
    if not rows:
        return dict.fromkeys(POLICIES, (base, None))
    joint = subset(rows, word, 0)
    alt = subset(shifted, word, 0)
    return {
        p: choose(z, base)
        for p, z in zip(
            POLICIES,
            (
                rows,
                joint,
                subset(joint, word, 1),
                subset(joint, mode, 1),
                subset(alt, word, 1),
            ),
            strict=True,
        )
    }
