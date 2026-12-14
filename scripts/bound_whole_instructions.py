"""Construct compatible design sets and certify losses for deterministic key-only instructions."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from compare_visible_repairs import pair
from direct_gather_mode import finish
from fit_stitch_address_table import addresses
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact

LEVELS = ("address", "topology", "roles")


def window(kind, ratio, length):
    if kind == "seam_equal":
        return Fraction(0), Fraction(0)
    if kind not in ("gather", "ease") or not length > 0:
        raise ValueError("Invalid label")
    center = Fraction(float(ratio))
    delta = 3 * (center + int(kind == "ease")) / Fraction(float(length))
    if kind == "ease":
        return max(Fraction(0), center - delta), min(Fraction(1, 2), center + delta)
    return max(Fraction(11, 10), center - delta), center + delta


def design(ref):
    obj = json.loads(ref["geometry_text"])
    triples = [s[:3] for s in obj["stitches"]]
    local = list(addresses({"panels": obj["panels"], "stitches": triples}))
    labels = expected(*reference(ref))
    topology = compact([[(p["name"], len(p["edges"])) for p in obj["panels"]], triples])
    facts = []
    for (a, b, _), (_, keys, rev, _) in zip(triples, local, strict=True):
        addr = pair(a, b)
        kind, donor, value, length = labels.pop(addr)
        role = (kind, 0 if kind == "seam_equal" else addr.index(donor))
        lo, hi = window(kind, value, length)
        if lo > hi:
            raise ValueError("Unrealizable instruction")
        facts.append(((keys, rev), role, lo, hi))
    if labels or not facts:
        raise ValueError("Incomplete label list")
    return topology, tuple(t[1] for t in facts), facts


def group(designs, level):
    groups = defaultdict(dict)
    for i, (top, roles, facts) in enumerate(designs):
        for j, (local, role, lo, hi) in enumerate(facts):
            key = {"address": local, "topology": (top, j), "roles": (top, roles, j)}[
                level
            ]
            if i in groups[key]:
                raise ValueError("Duplicate local key within design")
            groups[key][i] = (role, lo, hi)
    return list(groups.values())


def conflicts(groups, n):
    # Each edge retains a concrete key index where simultaneous success is impossible.
    reasons = {}
    flags = defaultdict(int)
    adj = [set() for _ in range(n)]
    for k, items in enumerate(groups):
        for (i, (a, l, r)), (j, (b, u, v)) in combinations(items.items(), 2):
            cause = 1 if a != b else 2 if r < u or v < l else 0
            if cause:
                adj[i].add(j)
                adj[j].add(i)
                edge = (min(i, j), max(i, j))
                flags[edge] |= cause
                if edge not in reasons:
                    reasons[edge] = (k, cause)
    return adj, flags, reasons


def partition(adj, order):
    cliques = []
    for v in order:
        for clique in cliques:
            if clique <= adj[v]:
                clique.add(v)
                break
        else:
            cliques.append({v})
    return [sorted(c) for c in cliques]


def feasible(groups, chosen):
    chosen = set(chosen)
    witness = []
    for k, entries in enumerate(groups):
        obs = [v for i, v in entries.items() if i in chosen]
        if not obs:
            continue
        left = max(l for _, l, _ in obs)
        right = min(h for _, _, h in obs)
        if left > right or len({a for a, _, _ in obs}) != 1:
            raise ValueError("Incompatible assignments")
        witness.append([k, obs[0][0], str((left + right) / 2)])
    return witness


def certificates(adj):
    n = len(adj)

    def pick(reverse, high, cover):
        active = set(range(n))
        seq = []
        while active:
            v = min(
                active,
                key=lambda j: (
                    (-1 if high else 1) * len(adj[j] & active),
                    -j if reverse else j,
                ),
            )
            seq.append(v)
            active.remove(v)
            if not cover:
                active.difference_update(adj[v])
        return partition(adj, seq) if cover else sorted(seq)

    options = [(rev, high) for rev in (True, False) for high in (True, False)]
    valid = max((pick(r, h, False) for r, h in options), key=len)
    cover = min((pick(r, h, True) for r, h in options), key=len)
    if sorted(i for c in cover for i in c) != list(range(n)) or any(
        j not in adj[i] for c in cover for i, j in combinations(c, 2)
    ):
        raise ValueError("Invalid clique certificate")
    if len(valid) > len(cover) or any(j in adj[i] for i, j in combinations(valid, 2)):
        raise ValueError("Conflicting set")
    return valid, cover


def analyze(designs):
    result = []
    evidence = {}
    prev = None
    n = len(designs)
    for level in LEVELS:
        groups = group(designs, level)
        adj, flags, reasons = conflicts(groups, n)
        if prev is not None and not set(flags) <= prev:
            raise ValueError("Keys failed to refine")
        prev = set(flags)
        selected, cover = certificates(adj)
        assignments = feasible(groups, selected)
        counts = {
            "n": n,
            "seams": sum(map(len, groups)),
            "keys": len(groups),
            "repeated": sum(len(g) > 1 for g in groups),
            "exposed": sum(bool(v) for v in adj),
            "conflicts": len(flags),
            "role_only": sum(x == 1 for x in flags.values()),
            "amount_only": sum(x == 2 for x in flags.values()),
            "both": sum(x == 3 for x in flags.values()),
            "compatible": len(selected),
            "upper": len(cover),
            "unavoidable": n - len(cover),
            "exact": int(len(cover) == len(selected)),
        }
        result.append(dict(method=level, **counts))
        evidence[level] = {
            "assignment": assignments,
            "selected": selected,
            "partition": cover,
            "witnesses": [
                [i, j, *reasons[i, j]] for c in cover for i, j in combinations(c, 2)
            ],
        }
    return result, evidence


def run(data, refs, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private output only")
    cases = cohort(data, refs)[: 8 if first else 500]
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_coupled_images",
                    "compare_visible_repairs",
                    "fit_stitch_address_table",
                    "score_rule_recovery",
                    "score_stitch_program",
                )
            ),
            "refs": digest(refs),
            "paired": digest(data / "paired.json"),
        },
    )
    designs = [design(r) for r in cases]
    if not first:
        stamp = read(out / "first/done.json")
        if stamp["source"] != digest(out / "protocol.json") or any(
            digest(out / f) != v for f, v in stamp["files"].items()
        ):
            raise ValueError("Pilot drift")
        if analyze(designs[:8])[0] != read(out / "pilot.json")["metrics"]:
            raise ValueError("Different first eight")
    metrics, proof = analyze(designs)
    name = "pilot.json" if first else "bounds.json"
    record_json(
        out / name,
        {
            "metrics": metrics,
            "proof": proof,
            "designs": [r["design_id"] for r in cases],
            "index_origin": 0,
        },
    )
    finish(
        out,
        "first" if first else "all",
        {name: digest(out / name)},
        {"scores.csv": metrics},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
