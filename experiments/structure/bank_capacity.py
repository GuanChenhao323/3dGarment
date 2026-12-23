"""Filter target placements by feasible reader decisions, then check complete witnesses."""

from bisect import bisect_left
from collections import defaultdict
from statistics import median

from audit_ordered_instructions import annotated, match, quality, rings

from experiments.structure import bank_readout as reader
from experiments.structure import port_capacity as cap

model = reader.model
LEVEL = {
    "shape": 1,
    "kind": 2,
    "direction": 3,
    "fixed": 4,
    "values": 4,
    "roles": 3,
    "medians": 4,
    "both": 4,
}
CHAINS = (
    ("shape", "kind", "direction", "fixed"),
    ("direction", "values", "both"),
    ("fixed", "values"),
    ("direction", "roles", "medians", "both"),
    ("fixed", "medians"),
)


def catalog(paired):
    amounts = defaultdict(lambda: defaultdict(list))
    for _, _, g in model.base.rows(paired, "program", 0, 10000):
        for key, c, t in model.extract(g)[1]:
            amounts[key][c].append(t)
    if sum(len(v) for d in amounts.values() for v in d.values()) != 301662:
        raise ValueError("Incomplete training")
    bank = {}
    values = {}
    for k, d in amounts.items():
        bank[k] = (
            min(d, key=lambda c: (-len(d[c]), c)),
            {c: float(median(v)) for c, v in d.items()},
        )
        values[k] = {c: sorted({*v, bank[k][1][c]}) for c, v in d.items()}
    return bank, values


def nearest(numbers, value):
    j = bisect_left(numbers, value)
    return min(numbers[max(0, j - 1) : j + 1], key=lambda z: (abs(z - value), z))


def mark(c, t, rev):
    kind = "seam_equal" if not c else "ease" if c < 3 else "gather"
    return kind, bool(c and (c - 1) % 2 == rev), t, None


def permitted(truth, rev, chosen, values):
    c, med = chosen
    fixed = c, med[c]
    out = {"shape": fixed}
    q = quality(mark(*fixed, rev), truth)
    for mode in ("kind", "direction", "fixed"):
        if q >= LEVEL[mode]:
            out[mode] = fixed
    for r, t in med.items():
        level = quality(mark(r, t, rev), truth)
        if level < 3:
            continue
        if "roles" in out:
            raise ValueError("Non-unique directed role")
        out["roles"] = r, t
        if level >= 4:
            out["medians"] = r, t
        z = nearest(values[r], truth[2]) if r else t
        if quality(mark(r, z, rev), truth) >= 4:
            out["both"] = r, z
            if r == c:
                out["values"] = r, z
    return out


def filter_placements(domain, truth, bank, values):
    cache = {}
    subsets = {m: {p: [] for p in domain} for m in LEVEL}
    for p, candidates in domain.items():
        for candidate in candidates:
            allowed = set(LEVEL)
            for edge, label in candidate[4].items():
                if (edge, label) not in cache:
                    key, rev = label
                    cache[edge, label] = permitted(
                        truth[1][edge[0]][2], rev, bank[key[:4]], values[key[:4]]
                    )
                allowed.intersection_update(cache[edge, label])
            for m in allowed:
                subsets[m][p].append(candidate)
    return subsets, cache


def materialize(witness, cache, bank, mode):
    choices = {}
    for row in witness.values():
        for edge, label in row[4].items():
            key = label[0][:4]
            c, t = cache[edge, label][mode]
            if choices.setdefault(key, (edge, c, t)) != (edge, c, t):
                raise ValueError("Conflicting seam decisions")
    selected = [(p, v) for p, v, _, _, _ in witness.values()]
    custom = {k: (c, {c: t}) for k, (_, c, t) in choices.items()}
    plan = model.assemble(selected, custom, False)
    if (
        mode in ("shape", "kind", "direction", "fixed")
        and model.assemble(selected, bank, False) != plan
    ):
        raise ValueError("Changed readout")
    if len(plan["stitches"]) != len(choices):
        raise ValueError("Missing command")
    return plan


def check(z):
    for chain in CHAINS:
        resolved = [z[m] for m in chain if z[m] >= 0]
        if resolved != sorted(resolved, reverse=True):
            raise ValueError("Invalid nesting")


def audit(gold, lookup, bank, values):
    domain = cap.domain(gold, bank, lookup, False, 1)
    subsets, choices = filter_placements(domain, gold, bank, values)
    scores = {}
    proofs = {}
    target = rings(gold, False)
    for m, d in subsets.items():
        state, witness, n = cap.search(d)
        scores[m] = state
        plan = None
        if state == 1:
            plan = materialize(witness, choices, bank, m)
            predicted = annotated(cap.grade.layout(plan), ops=plan["operations"])
            if match(rings(predicted, False), target) < LEVEL[m]:
                raise ValueError("Independent cyclic check failed")
        proofs[m] = {"nodes": n, "plan": plan}
    check(scores)
    return scores, proofs
