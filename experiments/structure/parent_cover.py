"""Exact source covers and complementary exchanges over positive and absent choices."""

from functools import cache


def ids(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def bits(values):
    result = 0
    for i in values:
        result |= 1 << int(i)
    return result


def minimal(requirements):
    """A subset of sources is harder to hit. Superset obligations can be dropped."""
    result = []
    for row in sorted(set(requirements), key=lambda v: (v.bit_count(), v)):
        if not any(x & row == x for x in result):
            result.append(row)
    return tuple(result)


def cover(requirements):
    groups = minimal(requirements)
    if groups and not groups[0]:
        return None

    @cache
    def recurse(todo):
        if not todo:
            return ()
        # Every cover must choose a donor from the rarest outstanding set.
        # Partition those donors by identical remaining obligations.
        choices = {0: groups[todo[0]]}
        for j in todo[1:]:
            nxt = {}
            for rest, pool in choices.items():
                if pool & groups[j]:
                    nxt[rest] = pool & groups[j]
                if pool & ~groups[j]:
                    nxt[rest | (1 << j)] = pool & ~groups[j]
            choices = nxt
        best = None
        visited = []
        for rest in sorted(choices, key=lambda x: (x.bit_count(), x)):
            if any(prev & rest == prev for prev in visited):
                continue
            visited.append(rest)
            one = next(ids(choices[rest]))
            tail = recurse(tuple(ids(rest)))
            trial = (one, *tail)
            if best is None or len(trial) < len(best):
                best = trial
            if len(best) <= 2:
                # A single donor could only occur in the first, zero-rest group.
                break
        return best

    return recurse(tuple(range(len(groups))))


def intersect(values, universe):
    pool = universe
    for v in values:
        pool &= v
        if not pool:
            break
    return pool


def reciprocal(allowed, rows, occupied, accept):
    """Every absent decision must be absent on at least one side, too."""
    groups = minimal(allowed.values())
    universe = (1 << len(rows)) - 1
    for a in ids(groups[0]):
        bit = 1 << a
        pool = intersect((r for r in groups if not bit & r), universe ^ bit)
        if not pool:
            continue
        for key in rows[a].keys() - allowed.keys():
            pool &= ~occupied[key]
        for b in ids(pool):
            take = {k: (a if mask & bit else b) for k, mask in allowed.items()}
            if accept(a, b, take):
                return (a, b), take
    return None


def regional(allowed, rows, occupied, band, accept):
    universe = (1 << len(rows)) - 1
    options = {
        k: allowed[k] if k in allowed else universe ^ v for k, v in occupied.items()
    }
    for split in (1, 2, 3):
        top = intersect((r for k, r in options.items() if band[k] < split), universe)
        low = intersect((r for k, r in options.items() if band[k] >= split), universe)
        if not low or not top:
            continue
        for a in ids(top):
            for b in ids(low & ~(1 << a)):
                take = {k: (a if band[k] < split else b) for k in allowed}
                if accept(a, b, take):
                    return (a, b), take, split
    return None
