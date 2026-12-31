"""Diagnostic only. Separate unavailable commands from errors in matching two generated drafts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest
from score_rule_recovery import agreement, expected
from seam_fragments import signature

from experiments.structure import grade_parallel_commands as prev

pred = prev.pred
store = prev.store
src = prev.src
SPEC = Path("docs/parallel-address-audit.md")
STUDY = "parallel_address_audit"
CATEGORIES = ("neither", "recipient", "donor", "different", "reversed", "same")
OPTIONS = ("lookup", "transfer", "continued", "choice", "aligned", "all")
ISSUES = ("absent", "kind", "side", "value")


def alignment(text, trace):
    g = json.loads(text)
    by_addr = {}
    for i, ((a, b, _), record, word) in enumerate(
        zip(g["stitches"], trace, pred.addresses(g), strict=True)
    ):
        if record["stitch"] != i:
            raise ValueError("Order")
        if record["source"] == "gt_match":
            u, v = record["gt"]
            by_addr[word[1][0]] = {tuple(a): tuple(u), tuple(b): tuple(v)}
        elif record["source"] == "unmatched":
            by_addr[word[1][0]] = None
        else:
            raise ValueError("Not independent")
    return by_addr


def identity(a, b):
    if not a:
        return "donor" if b else "neither"
    if not b:
        return "recipient"
    if a.keys() != b.keys():
        raise ValueError("Different predicted endpoints")
    if set(a.values()) != set(b.values()):
        return "different"
    return "same" if a == b else "reversed"


def assess(truth, edges, op):
    kind, side, value, length = truth[pred.pair(*edges.values())]
    direction = {v: k for k, v in edges.items()}[side]
    a = agreement(kind, value, length, op, direction)
    if a.get("three"):
        return "ok"
    if not a.get("kind"):
        return "kind"
    if not a.get("side"):
        return "side"
    return "value"


def audit(text, draw, grade, proposal, plan, ref):
    g = grade["results"]["geometry_procedure"]
    if proposal is None:
        if not g["generation_rejected"]:
            raise ValueError("Rejection drift")
        return None
    gt = expected(*src.reference(ref))
    tg = text["geometry"]
    lookup = pred.indexed(tg, pred.unwrap(draw["geometry"], "procedure")["operations"])
    continued = pred.indexed(tg, plan["projection"]["operations"])
    recipient = alignment(tg, grade["proof"]["geometry"]["initial"])
    donor = {}
    emitted = {}
    if proposal["valid"]:
        td = text["program"]
        donor = alignment(td, grade["proof"]["program"]["initial"])
        emitted = pred.indexed(
            td, pred.unwrap(draw["program"], "emitted")["operations"]
        )
    if not (
        recipient.keys() == lookup.keys() == continued.keys()
        and emitted.keys() == donor.keys()
        and len(recipient.keys() & donor.keys()) == proposal["overlap"]
    ):
        raise ValueError("Changed predictions")
    other = {}
    for key, edges in donor.items():
        if edges:
            # Scoring on the donor keeps the side identified by the reference.
            # Its result is invariant to moving both endpoints through this map.
            pair = pred.pair(*edges.values())
            if pair in other:
                raise ValueError("Repeated reference link")
            other[pair] = assess(gt, edges, emitted[key])
    bins = {k: Counter() for k in CATEGORIES}
    misses = Counter(dict.fromkeys(OPTIONS, 0))
    problems = Counter()
    for key, a in recipient.items():
        shared = key in donor
        if shared:
            z = bins[identity(a, donor[key])]
            z["n"] += 1
        if not a:
            continue
        x = assess(gt, a, lookup[key]) == "ok"
        y = assess(gt, a, emitted.get(key, lookup[key])) == "ok"
        c = assess(gt, a, continued[key]) == "ok"
        status = other.get(pred.pair(*a.values()), "absent")
        if shared:
            z.update(
                lookup=int(x),
                transfer=int(y),
                continued=int(c),
                gain=int(y and not x),
                loss=int(x and not y),
            )
        choice = x or y
        aligned = choice or status == "ok"
        if not aligned:
            problems[status] += 1
        for k, v in zip(OPTIONS, (x, y, c, choice, aligned, aligned or c), strict=True):
            misses[k] += int(not v)
    if g["matched"] - misses["lookup"] != g["correct"] or (
        g["complete"] and int(misses["lookup"] == 0) != g["full_rule"]
    ):
        raise ValueError("Lookup drift")
    return {
        "identity": {k: dict(v) for k, v in bins.items()},
        "complete": g["complete"],
        "matched": g["matched"],
        "misses": dict(misses),
        "problems": dict(problems),
    }


def tables(rows):
    valid = [r["audit"] for r in rows if r["audit"] is not None]
    complete = [r for r in valid if r["complete"]]
    identity_rows = []
    for k in CATEGORIES:
        identity_rows.append(
            {
                "identity": k,
                **{
                    m: sum(r["identity"][k].get(m, 0) for r in valid)
                    for m in ("n", "lookup", "transfer", "continued", "gain", "loss")
                },
            }
        )
    if (len(rows), len(valid), len(complete), sum(t["n"] for t in identity_rows)) != (
        500,
        474,
        141,
        8046,
    ):
        raise ValueError("Denominator")
    options = []
    for k in OPTIONS:
        options.append(
            {
                "method": k,
                "n": len(rows),
                "complete": len(complete),
                "full": sum(r["misses"][k] == 0 for r in complete),
                "misses": sum(r["misses"][k] for r in complete),
                "both": sum(
                    r["misses"][k] == r["misses"]["continued"] == 0 for r in complete
                ),
                "correct": sum(r["matched"] - r["misses"][k] for r in valid),
            }
        )
    gaps = []
    for c in (0, 1):
        part = [
            r
            for r in complete
            if int(not r["misses"]["continued"]) == c and r["misses"]["aligned"]
        ]
        gaps.append(
            {
                "continued": c,
                "n": len(part),
                **{k: sum(r["problems"].get(k, 0) for r in part) for k in ISSUES},
            }
        )
    return {
        "parallel_identity.csv": identity_rows,
        "parallel_options.csv": options,
        "parallel_gaps.csv": gaps,
    }


def run(root, val, adr, refs, full, published):
    hashes, get, _, cases, texts, truth = src.load_sources(val, adr, refs)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": {k: prev.ARCHIVES[k] for k in (pred.STUDY, "protection_transfer")},
        "refs": digest(refs),
        "draw": hashes,
        "helpers": signature(
            ("score_rule_recovery", "paired8_transfer", "fit_stitch_address_table")
        ),
        "modules": [digest(Path(m.__file__)) for m in (pred, prev, store)],
    }

    def process(i, items, sig):
        r, p = items
        a, b, h = get(i)
        ref = truth[i - 1]
        if not (
            r["draw"] == p["input"][0] == h["draw8"]
            and all(
                cases[i - 1][k] == ref[k] for k in ("design_id", "garment_id", "images")
            )
        ):
            raise ValueError("Mixed drafts")
        return {
            "grade": h["grade8"],
            "audit": audit(
                {k: v[i - 1] for k, v in texts.items()},
                a["drawings"],
                b,
                r["result"],
                p["plan"],
                ref,
            ),
        }

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
