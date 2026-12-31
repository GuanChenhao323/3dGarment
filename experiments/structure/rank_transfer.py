"""Reindex a fixed sewn program without choosing new partners or commands."""

from collections import Counter

ARMS = ("joint", "occupancy", "kind", "directed")


def ranks(layout):
    sizes, links = layout
    used = {p: set() for p in sizes}
    if any(n < 1 for n in sizes.values()):
        raise ValueError("Invalid boundary")
    for a, b, flag in links:
        if flag not in (0, 1):
            raise ValueError("Invalid orientation")
        for p, i in (a, b):
            if not 0 <= i < sizes[p] or i in used[p]:
                raise ValueError("Invalid or repeated endpoint")
            used[p].add(i)
    masks = {p: (sizes[p], tuple(sorted(row))) for p, row in used.items()}
    ids = {(p, i): (p, j) for p, (_, row) in masks.items() for j, i in enumerate(row)}
    return masks, [(ids[tuple(a)], ids[tuple(b)], flag) for a, b, flag in links]


def render(masks, links):
    def edge(t):
        p, i = t
        return (p, masks[p][1][i])

    out = (
        {p: n for p, (n, _) in masks.items()},
        [(edge(a), edge(b), flag) for a, b, flag in links],
    )
    if ranks(out) != (masks, links):
        raise ValueError("Invalid transfer")
    return out


def compatible(candidate, current):
    return candidate is not None and len(candidate[1]) == len(current[1]) > 0


def transfer(k, roster):
    if set(roster) != set(ARMS):
        raise ValueError("Four sealed predictions required")
    source = roster[k]
    out = {t: dict(source) for t in ("source", "vote", *(p for p in ARMS if p != k))}
    for p, row in source.items():
        votes = Counter([row])
        for arm in ARMS:
            if arm == k:
                continue
            peer = roster[arm].get(p)
            if compatible(peer, row):
                out[arm][p] = peer
                votes[peer] += 1
        winner, n = votes.most_common(1)[0]
        if n >= 3:
            out["vote"][p] = winner
    return out


def active(masks):
    return {p: len(row) for p, (_, row) in masks.items() if row}


def pairs(links):
    return {tuple(sorted((a, b))): flag for a, b, flag in links}


def limits(source, target, candidates):
    masks, links = source
    truth, goal = target
    x, y = active(masks), active(truth)
    same = x == y
    rank = same and pairs(links).keys() == pairs(goal).keys()
    fixed = rank and all(truth[p][1][-1] < masks[p][0] for p in x)
    menu = rank and all(
        any(m[p][1] == truth[p][1] for m in candidates.values()) for p in x
    )
    return {
        "slots": int(x.keys() == y.keys()),
        "degree": int(same),
        "rank": int(rank),
        "fixed": int(fixed),
        "menu": int(menu),
    }


def forced(source, target):
    masks, links = source
    truth, _ = target
    if active(masks) != active(truth):
        raise ValueError("Different active slots or degrees")
    return render({p: truth[p] if row[1] else row for p, row in masks.items()}, links)
