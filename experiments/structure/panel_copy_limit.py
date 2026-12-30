"""Minimum whole-panel copy/delete edits for cyclic occupancy profiles."""

from collections import Counter

from experiments.structure.occupancy_distance import check, masks


def rotation(n, used):
    bits = tuple(int(i in used) for i in range(n))
    return min(bits[j:] + bits[:j] for j in range(n))


def profile(data, mode):
    if data is None:
        return {}
    if mode == "sizes":
        return dict(data[0])
    u = masks(data)
    if mode == "oriented":
        return {k: len(v) for k, v in u.items()}
    check(mode == "exact")
    return {k: rotation(data[0][k], v) for k, v in u.items()}


def limits(p, t, donor, shift):
    available = Counter(p)
    need = Counter(t)
    diff = need - available
    deficit = diff.total()
    extra = (available - need).total()
    absent = set(diff) - set(available)
    missing = sum(diff[k] for k in absent)
    check(deficit - extra == need.total() - available.total())
    if absent:
        status = "absent"
    elif deficit and extra:
        status = "both"
    elif deficit:
        status = "copy"
    elif extra:
        status = "delete"
    else:
        status = "same"
    return {
        "status": status,
        "extra": extra,
        "copies": deficit - missing,
        "missing": missing,
        "possible": int(not absent),
        "matched": int(absent <= set(donor)),
        "shift": int(absent <= set(shift)),
    }


def construct(source, donor, target, mode):
    """Choose distinct originals before copying, with the donor filling absent profiles."""
    sources = [source, donor]
    used = [masks(d) if d else {} for d in sources]
    wanted = masks(target)
    pool = {}
    for j, data in enumerate(sources):
        for k, v in profile(data, mode).items():
            pool.setdefault(v, []).append((j, k))
    counter = Counter()
    sizes = {}
    origin = {}
    addresses = {}
    for y, v in profile(target, mode).items():
        choices = pool[v]
        if choices[0][0] == 0:
            choices = [r for r in choices if r[0] == 0]
        j, x = choices[counter[v] % len(choices)]
        counter[v] += 1
        n = sources[j][0][x]
        sizes[y] = n
        origin[y] = [j, x]
        if mode == "oriented":
            pairs = zip(sorted(wanted[y]), sorted(used[j][x]), strict=True)
        else:
            check(mode == "exact" and n == target[0][y])
            offset = next(
                i for i in range(n) if {(q + i) % n for q in wanted[y]} == used[j][x]
            )
            pairs = ((q, (q + offset) % n) for q in wanted[y])
        for a, b in pairs:
            addresses[y, a] = (y, b)
    result = sizes, [(addresses[a], addresses[b], f) for a, b, f in target[1]]
    after = masks(result)
    check(all(after[y] == used[j][x] for y, (j, x) in origin.items()))
    return result, origin
