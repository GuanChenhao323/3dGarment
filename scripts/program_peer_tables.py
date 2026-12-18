"""Equally weight each recipient and enumerate incompatible complete pairs."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

FIELDS = (
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "no_match",
    "complete",
    "matched",
    "kind",
    "side",
    "correct",
    "full_rule",
    "t2",
    "verified",
    "own",
    "joint",
    "t1_fail",
    "repair",
    "harm",
    "iou_ppm",
    "f1_ppm",
)
OUTCOMES = ("full_rule", "verified", "joint", "t2", "own", "t1_fail")
METHODS = ("equal", "procedure", "emitted", "peer")


def radius(x):
    k, _, v, length = x
    if k not in ("gather", "ease") or length <= 0:
        raise ValueError("Invalid directed interval")
    return 3 * (Fraction(v) + int(k == "ease")) / Fraction(length)


def conflict(a, b):
    if a[0] != b[0]:
        return "kind"
    if a[0] == "seam_equal":
        return None
    if a[1] != b[1]:
        return "donor"
    if abs(Fraction(a[2]) - Fraction(b[2])) > radius(a) + radius(b):
        return "value"
    return None


def collisions(groups):
    totals = Counter()
    for group in groups.values():
        if len(group) < 2:
            continue
        totals["repeated"] += 1
        complete = [r for r in group if r["requests"]]
        if len(complete) >= 2:
            totals["multiple"] += 1
        for a, b in combinations(complete, 2):
            totals["pairs"] += 1
            if a["requests"].keys() != b["requests"].keys():
                raise ValueError("Changed graph")
            reasons = {
                conflict(u, b["requests"][k]) for k, u in a["requests"].items()
            } - {None}
            if reasons:
                totals["conflict"] += 1
                totals.update(reasons)
                for m in ("full_rule", "verified", "joint"):
                    totals[m] += int(all(r["scores"]["emitted"][m] for r in (a, b)))
    return [
        {
            k: totals[k]
            for k in (
                "repeated",
                "multiple",
                "pairs",
                "conflict",
                "kind",
                "donor",
                "value",
                "full_rule",
                "verified",
                "joint",
            )
        }
    ]


def summarize(data):
    total = {k: Counter() for k in METHODS}
    effects = Counter()
    for r in data:
        own = r["scores"]["emitted"]
        choices = list(r["owners"].values()) or ["emitted"]
        for m in METHODS[:-1]:
            total[m].update(r["scores"][m])
        for key, freq in Counter(choices).items():
            s = r["scores"][key]
            w = Fraction(freq, len(choices))
            total["peer"].update({k: w * v for k, v in s.items()})
            for k in OUTCOMES:
                if own[k] != s[k]:
                    effects[k, "higher" if own[k] > s[k] else "lower"] += w
    return total, effects


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing rank")
    groups = defaultdict(list)
    for r in rows:
        if r["key"]:
            groups[r["key"]].append(r)
    subs = defaultdict(list)
    for r in rows:
        own = r["scores"]["emitted"]
        if bool(r["requests"]) != bool(own["complete"]):
            raise ValueError("Missing requirements")
        if set(map(int, r["owners"])) != {
            s["rank"] for s in groups.get(r["key"], []) if s is not r
        }:
            raise ValueError("Donor set changed")
        subs["all"].append(r)
        if r["owners"]:
            subs["repeat"].append(r)
            active = any(v != "emitted" for v in r["owners"].values())
            subs["variable" if active else "invariant"].append(r)
            if active:
                subs["complete" if own["complete"] else "incomplete"].append(r)
        elif r["key"]:
            subs["singleton"].append(r)
        else:
            subs["rejected"].append(r)
    scores = []
    contrasts = []
    for tag, data in subs.items():
        n = len(data)
        tot, d = summarize(data)
        if tag == "all" and [
            tot["emitted"][k]
            for k in (
                "full_rule",
                "verified",
                "joint",
                "correct",
                "matched",
                "complete",
                "generation_rejected",
            )
        ] != [67, 76, 64, 6557, 7632, 126, 32]:
            raise ValueError("Original score drift")
        for m in METHODS:
            score = {
                k: round(tot[m][k] / n)
                if k.endswith("_ppm")
                else round(tot[m][k] * 1000000)
                for k in FIELDS
            }
            scores.append({"support": tag, "method": m, "n": n, **score})
        for k in OUTCOMES:
            hi, lo = d[k, "higher"], d[k, "lower"]
            if hi - lo != tot["emitted"][k] - tot["peer"][k]:
                raise ValueError("Changed pairs")
            contrasts.append(
                {
                    "support": tag,
                    "metric": k,
                    "n": n,
                    "higher_micro": round(hi * 1000000),
                    "lower_micro": round(lo * 1000000),
                    "change_ppm": round((hi - lo) * 1000000 / n),
                }
            )
    return {
        "program_peer_scores.csv": scores,
        "program_peer_changes.csv": contrasts,
        "program_peer_conflicts.csv": collisions(groups),
    }
