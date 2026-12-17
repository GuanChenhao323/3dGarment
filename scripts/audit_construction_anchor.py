"""Replay geometry against frozen pre-allocation correspondences, without rematching."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from check_typed_draws import OUTPUT
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from draw_typed_construction import ARMS, TIMING
from free_boundary_lengths import restore
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort, displacement
from score_rule_recovery import agreement, expected, pair, score
from score_stitch_program import parse_output, reference
from score_stitch_vertex import compare
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

INPUTS = {
    "typed_construction": "draw_typed_construction",
    "neutral_grade": "grade_neutral_joint",
    "typed_verify": "verify_typed_transfer",
    "draw": "draw_conditional_links",
}
NEUTRAL = "fbeb24bae490f994e3ec6ab287d34b755c33c029a0e3d5bde28d6d72d31ecc01"
VERIFY = "2dc58528c8d705a34d7d9f1cb400ecd6e2253fb92bda89ff0c83363a6afc9670"
WRONG = ("equal", "gather", "opposite", "amount")
OTHER = ("shared", "disjoint")
CATEGORIES = (*WRONG, "correct", *OTHER)


def reason(op, truth, donor):
    kind, _, value, length = truth
    if op[0] != "ease":
        raise ValueError("Changed target is not ease")
    if kind == "seam_equal":
        return "equal"
    if kind == "gather":
        return "gather"
    test = agreement(kind, value, length, op, donor)
    if not test.get("side", 0):
        return "opposite"
    return "correct" if test["three"] else "amount"


def classify(stitches, links, truth, ops, oracle, before, after):
    changed = {j for j, (x, y) in enumerate(zip(before, after, strict=True)) if x != y}
    panels = {a[0] for j in changed for a in stitches[j][:2]}
    by_key = {pair(*v[1:3]): i for i, v in enumerate(oracle)}
    labels = {}
    unmatched = Counter()
    for j, (s, link, op) in enumerate(zip(stitches, links, ops, strict=True)):
        touch = any(a[0] in panels for a in s[:2])
        group = "shared" if touch else "disjoint"
        if j in changed and op[0] != "ease":
            raise ValueError("Unplanned intervention")
        if link["source"] == "unmatched":
            unmatched["direct" if j in changed else group] += 1
            continue
        idx = by_key[pair(*s[:2])]
        target = oracle[idx]
        ga, gb = link["gt"]
        truth_row = truth[pair(ga, gb)]
        donor = tuple(s[0] if tuple(ga) == truth_row[1] else s[1])
        if target[0] != truth_row[0] or (
            target[0] != "seam_equal"
            and (tuple(target[1]) != donor or target[3] != truth_row[2])
        ):
            raise ValueError("Changed independent request")
        labels[idx] = reason(op, truth_row, donor) if j in changed else group
    if len(labels) != len(oracle) or len(labels) + sum(unmatched.values()) != len(
        stitches
    ):
        raise ValueError("Lost correspondence")
    return [labels[j] for j in range(len(oracle))], dict(unmatched)


def outcome(raw, final, matched, full):
    return {
        "matched": matched,
        "initial_bad": len(raw),
        "final_bad": len(final),
        "repaired": len(raw - final),
        "harmed": len(final - raw),
        "initial_pass": int(full and not raw),
        "final_pass": int(full and not final),
    }


def evaluate(items, truth):
    p, n, v, b = items
    parent = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]["geometry"]
    initial = n["proof"]["initial"]
    oracle = initial["ops"]
    links = initial["correspondence"]
    stitches = parent["stitches"]
    raw = parse_output(compact(parent), "geometry")[0]
    if compare(raw, oracle) != set(initial["bad"]):
        raise ValueError("Free replay")
    active = {k: p["entries"][p["owners"][k]] for k in ARMS}
    a = active["early"]
    own = expand(parent, a["rules"])
    z = score(truth, stitches, own, links)["all"]
    if any(active[k]["rules"] != a["rules"] for k in TIMING) or any(
        z[i] != v["scores"]["typed"][j]
        for i, j in (
            ("match", "matched"),
            ("complete", "complete"),
            ("three", "hits"),
            ("full_rule", "full_rule"),
        )
    ):
        raise ValueError("Different requests")
    categories, unmatched = classify(
        stitches, links, truth, own, oracle, active["no_ease"]["goal"], a["goal"]
    )
    cache = {}
    scores = {}
    for k, item in active.items():
        d = item["drawing"]
        if (
            d["status"] != "ok"
            or d["geometry"]["stitches"] != stitches
            or item["solution"]["status"] != "ok"
        ):
            raise ValueError("Different sealed outputs")
        key = compact([d, item["solution"]])
        if key not in cache:
            first = parse_output(compact(d["geometry"]), "geometry")[0]
            last = restore(first, **item["solution"]["step"])
            if displacement(first, last) > 10.00001:
                raise ValueError("Movement")
            init = compare(first, oracle)
            final = compare(last, oracle)
            cache[key] = {
                "pre": sorted(init),
                "post": sorted(final),
                "summary": outcome(init, final, len(oracle), z["complete"]),
            }
        scores[k] = cache[key]
    if a["goal"] == active["no_ease"]["goal"] and (
        scores["early"] != scores["no_ease"] or a != active["no_ease"]
    ):
        raise ValueError("Different controls on identical inputs")
    return {
        "complete": z["complete"],
        "correct": z["full_rule"],
        "treated": int(a["goal"] != active["no_ease"]["goal"]),
        "categories": categories,
        "unmatched": unmatched,
        "scores": scores,
    }


def decision(direct, other, total):
    if not 0 <= direct + other <= total or min(direct, other) < 0:
        raise ValueError("Bad partition")
    if total < 5:
        return "insufficient"
    if 2 * direct > total:
        return "direct"
    if 2 * other > total:
        return "propagated"
    return "mixed"


def tables(rows):
    totals = []
    fields = []
    decisions = []
    for tag, n in (("all", 500), ("complete", 181), ("correct", 94), ("treated", 218)):
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(group) != n:
            raise ValueError("Lost " + tag)
        for k in ARMS:
            a = [r["scores"][k]["summary"] for r in group]
            delta = [
                r["scores"][k]["summary"]["final_pass"]
                - r["scores"]["no_ease"]["summary"]["final_pass"]
                for r in group
            ]
            totals.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{m: sum(t[m] for t in a) for m in a[0]},
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                }
            )
        changes = {k: Counter() for k in CATEGORIES}
        for r in group:
            a, b = (r["scores"][k] for k in ("early", "no_ease"))
            x, y, u, v = (set(t) for t in (a["pre"], b["pre"], a["post"], b["post"]))
            for j, c in enumerate(r["categories"]):
                changes[c].update(
                    matched=1,
                    early_before=int(j in x),
                    control_before=int(j in y),
                    early_after=int(j in u),
                    control_after=int(j in v),
                    pre_gain=int(j in y and j not in x),
                    pre_loss=int(j in x and j not in y),
                    gain=int(j in v and j not in u),
                    loss=int(j in u and j not in v),
                    persists=int(j in x and j not in y and j in u and j not in v),
                )
        template = changes["disjoint"] or next(e for e in changes.values() if e)
        for k, x in changes.items():
            fields.append(
                {"support": tag, "category": k, **{j: x[j] for j in template}}
            )
        unmatched = {
            k: sum(r["unmatched"].get(k, 0) for r in group)
            for k in ("direct", "shared", "disjoint")
        }
        direct = sum(changes[k]["loss"] for k in WRONG)
        other = sum(changes[k]["loss"] for k in OTHER)
        total = direct + other + changes["correct"]["loss"]
        decisions.append(
            {
                "support": tag,
                "direct_wrong": direct,
                "other": other,
                "direct_correct": changes["correct"]["loss"],
                "loss": total,
                "mechanism": decision(direct, other, total),
                **{"unmatched_" + k: z for k, z in unmatched.items()},
            }
        )
    return {
        "anchor_scores.csv": totals,
        "anchor_effects.csv": fields,
        "anchor_mechanism.csv": decisions,
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in INPUTS.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    p = src["typed_construction"][0]
    n = src["neutral_grade"][0]
    if not (
        hashes["typed_construction"] == OUTPUT
        and hashes["neutral_grade"] == NEUTRAL
        and hashes["typed_verify"] == VERIFY
        and p["sources"]["draw"] == hashes["draw"] == n["sources"]["draw"]
        and p["paired"] == n["paired"] == digest(paired / "paired.json")
        and n["refs"] == digest(refs)
    ):
        raise ValueError("Changed sources")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **n["helpers"],
            **p["helpers"],
            **signature(
                (
                    *INPUTS.values(),
                    "check_typed_draws",
                    "score_rule_recovery",
                    "free_boundary_lengths",
                )
            ),
        },
        "sources": hashes,
        "plan": digest(Path("docs/construction-anchor.md")),
    }
    out = root / "construction_anchor"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if old != meta or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed results")
        print("Verified common Free correspondence")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        p, n, v, _ = items
        if not (
            p["input"]["draw"]
            == n["input"]["draw"]
            == v["input"]["draw"]
            == sig["draw"]
            and v["input"]["neutral_grade"] == sig["neutral_grade"]
            and v["input"]["typed_transfer"] == p["input"]["typed_transfer"]
        ):
            raise ValueError("Wrong image")
        row = evaluate(items, expected(*reference(truth[i - 1])))
        rows.append({"rank": i, "input": sig, **row})
        if i % 50 == 0:
            print("anchored", i, flush=True)
    data = {} if first else tables(rows)
    seal(out, meta, rows, first, data)
    if not first:
        print(render(data["anchor_mechanism.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
