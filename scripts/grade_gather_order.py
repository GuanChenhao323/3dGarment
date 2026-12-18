"""Assess disjoint same-address comparisons and complete-program candidate ceilings."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_program_peers import LOOK, study
from paired_controls import references
from paired_program_peers import archive, operations
from predict_stitch_program import digest
from read_gather_order import ALL, BASE, PLAN, PRED
from scipy.stats import binomtest
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact

READOUT = "b570f9069cea7a697b0a64f7d4a89b0d5044a64e1fb7ac264382a4f2f2eaa474"
GRADED = "ce05c023683271ea864a9c9c963a137458a5d99e8156cc8fc1701fce1fcc54a4"


def directed(g):
    sizes = {p["name"]: len(p["edges"]) for p in g["panels"]}
    return {pair(a, b): (s, sizes) for a, b, s, *_ in g["stitches"]}


def assess(text, item, old, z, v, ref):
    labels = expected(*reference(ref))
    info = directed(json.loads(ref["geometry_text"]))
    base = v["scores"]["emitted"]
    plans = z["plans"]
    nums = Counter()
    for t, _, val, _ in labels.values():
        if t == "gather":
            nums["targets"] += 1
            nums["nonmodal"] += int(abs(val - 1.1) > 1e-6)
    group = {
        "nonmodal": v["nonmodal"],
        "complete_other": v["complete_other"],
        "complete": base["complete"],
        "rejected": base["generation_rejected"],
        "novel": v["novel"],
    }
    if bool(nums["nonmodal"]) != bool(group["nonmodal"]):
        raise ValueError("Stratum mismatch")
    counts = {m: Counter() for m in ALL}
    events = []
    if "invalid" not in item:
        ops = {pair(*op[1:3]): op for op in operations(item, "emitted")}
        for (a, b, _), link in zip(
            json.loads(text)["stitches"],
            old["proof"]["program"]["initial"],
            strict=True,
        ):
            if link["source"] == "unmatched":
                continue
            if link["source"] != "gt_match":
                raise ValueError("Expected independent transfer")
            u, w = link["gt"]
            key = pair(u, w)
            kind, donor, value, length = labels[key]
            right = tuple(a if tuple(u) == donor else b)
            op = ops[pair(a, b)]
            plan = plans.get(compact(pair(a, b)))
            if (plan is not None) != (op[0] == "gather"):
                raise ValueError("Readout drift")
            is_gather = kind == "gather"
            other = is_gather and abs(value - 1.1) > 1e-6
            correct_side = is_gather and op[0] == "gather" and tuple(op[1]) == right
            nums.update(
                matched=1,
                gather=int(is_gather),
                other=int(other),
                directed=int(correct_side),
                oriented_other=int(correct_side and other),
            )
            hits = {}
            errs = {}
            for m, c in counts.items():
                pred = [*op[:3], plan["values"][m]] if plan else op
                acc = agreement(kind, value, length, pred, right)
                ok = acc.get("three", 0)
                hits[m] = ok
                c.update(correct=ok, gather=ok * is_gather, other=ok * other)
                if correct_side:
                    error = abs(pred[3] - value) * length / value
                    errs[m] = error
                    c["error"] += error
                    c["other_error"] += error * other
            nums["prior"] += max(hits[m] for m in BASE)
            nums["any"] += max(hits.values())
            nums["perfect_numbers"] += int(correct_side or hits["emitted"])
            if correct_side and other and plan["level"] == "exact":
                flip, sizes = info[key]
                side = tuple(w if tuple(u) == donor else u)
                events.append(
                    {
                        "predicted": plan["address"],
                        "reference": compact(
                            [
                                "gather",
                                donor,
                                side,
                                flip,
                                sizes[donor[0]],
                                sizes[side[0]],
                            ]
                        ),
                        "value": value,
                        "length": length,
                        "values": plan["values"],
                        "hits": hits,
                        "errors": errs,
                    }
                )
    for m, c in counts.items():
        c["full_rule"] = int(group["complete"] and c["correct"] == len(labels))
        if m in BASE and any(
            c[k] != v["scores"][m][k]
            for k in ("correct", "gather", "other", "full_rule")
        ):
            raise ValueError("Old policy mismatch")
    for k in ("prior", "any", "perfect_numbers"):
        nums[k + "_full"] = int(group["complete"] and nums[k] == len(labels))
    if (
        nums["prior_full"] != v["available"]
        or nums["matched"] != base["matched"]
        or nums["other"] != base["other_match"]
        or nums["oriented_other"] != base["other_side"]
    ):
        raise ValueError("Coverage drift")
    return {**group, "totals": nums, "scores": counts, "events": events}


def disjoint(a, b):
    return (
        abs(a["value"] - b["value"])
        > 3 * (a["value"] / a["length"] + b["value"] / b["length"]) + 1e-10
    )


def match(rows, strict):
    events = defaultdict(list)
    for r in rows:
        for e in r["events"]:
            events[r["rank"]].append(e)
    used = set()
    for i in sorted(events):
        if i in used:
            continue
        for j in sorted(events):
            if i >= j or j in used:
                continue
            options = []
            for a in events[i]:
                for b in events[j]:
                    if (
                        a["predicted"] != b["predicted"]
                        or (strict and a["reference"] != b["reference"])
                        or not disjoint(a, b)
                    ):
                        continue
                    options.append(
                        ((a["predicted"], a["reference"], b["reference"]), a, b)
                    )
            if options:
                key, a, b = min(options, key=lambda z: z[0])
                used.update((i, j))
                yield i, j, key, a, b
                break


def sign(a, b):
    return int(a > b + 1e-10) - int(a < b - 1e-10)


def test_p(win, loss):
    return (
        binomtest(win, win + loss, 0.5, alternative="greater").pvalue
        if win + loss
        else 1.0
    )


def order(rows, strict):
    stats = {m: Counter() for m in ALL}
    bykey = {m: Counter() for m in ALL}
    private = []
    for i, j, key, a, b in match(rows, strict):
        outcome = {
            m: sign(a["values"][m], b["values"][m]) * sign(a["value"], b["value"])
            for m in ALL
        }
        private.append({"first": i, "second": j, "address": key, "outcome": outcome})
        for m, h in outcome.items():
            stats[m].update(
                pairs=1,
                win=int(h > 0),
                loss=int(h < 0),
                tie=int(h == 0),
                above=int(h > outcome["shuffled"]),
                below=int(h < outcome["shuffled"]),
                hits=a["hits"][m] + b["hits"][m],
                error=a["errors"][m] + b["errors"][m],
            )
            bykey[m][key[0]] += h
    records = []
    for m, c in stats.items():
        p = test_p(c["win"], c["loss"])
        q = test_p(c["above"], c["below"])
        leave = c["win"] - c["loss"] - max(bykey[m].values(), default=0)
        records.append(
            {
                "support": "strict" if strict else "generated",
                "method": m,
                **{
                    k: c[k]
                    for k in ("pairs", "win", "tie", "loss", "above", "below", "hits")
                },
                "addresses": len(bykey[m]),
                "leave": leave,
                "mae_um": round(1000 * c["error"] / max(1, 2 * c["pairs"])),
                "chance_ppm": round(p * 1e6),
                "rotated_ppm": round(q * 1e6),
                "pass": int(c["pairs"] >= 20 and max(p, q) < 0.05 and leave > 0),
            }
        )
    return records, private


def tables(rows):
    results = []
    coverage = []
    for key, n in (
        ("all", 500),
        ("nonmodal", 303),
        ("complete_other", 37),
        ("novel", 42),
    ):
        seq = [r for r in rows if key == "all" or r[key]]
        if len(seq) != n:
            raise ValueError("Support changed")
        c = Counter()
        for r in seq:
            c.update(r["totals"])
        coverage.append(
            {
                "support": key,
                "n": n,
                **{k: sum(r[k] for r in seq) for k in ("complete", "rejected")},
                **{
                    k: c[k]
                    for k in (
                        "targets",
                        "nonmodal",
                        "matched",
                        "gather",
                        "other",
                        "directed",
                        "oriented_other",
                        "prior_full",
                        "any_full",
                        "perfect_numbers_full",
                    )
                },
                "events": sum(len(r["events"]) for r in seq),
            }
        )
        for m in ALL:
            s = Counter()
            for r in seq:
                s.update(r["scores"][m])
            results.append(
                {
                    "support": key,
                    "method": m,
                    "n": n,
                    **{k: s[k] for k in ("correct", "gather", "other", "full_rule")},
                    "mae_um": round(1000 * s["error"] / max(1, c["directed"])),
                    "other_um": round(
                        1000 * s["other_error"] / max(1, c["oriented_other"])
                    ),
                }
            )
    primary, _ = order(rows, True)
    other, _ = order(rows, False)
    gain = coverage[1]["any_full"] - next(
        x["full_rule"]
        for x in results
        if x["support"] == "nonmodal" and x["method"] == "emitted"
    )
    win = next(x["pass"] for x in primary if x["method"] == "log")
    return {
        "gather_order_pairs.csv": primary + other,
        "gather_order_coverage.csv": coverage,
        "gather_order_scores.csv": results,
        "gather_order_decision.csv": [
            {"signal": win, "gain": gain, "calibrate": int(win and gain >= 5)}
        ],
    }


def run(val, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(val, refs, draw, lookup)
    prior = root / "visual_gather_grade"
    pred = root / "gather_order"
    src = root / "visual_gather"
    out = root / "gather_order_grade"
    old, af = inputs(prior, "all", "grade_visual_gather_votes")
    meta, zf = inputs(pred, "all", "read_gather_order")
    _, pf = inputs(src, "all", "visual_gather_votes")
    if (
        any(
            digest(k / "all/done.json") != h
            for k, h in ((pred, READOUT), (prior, GRADED), (src, PRED))
        )
        or meta["plan"] != digest(PLAN)
        or old["refs"] != digest(refs)
        or old["lookup"] != LOOK
    ):
        raise ValueError("Inputs changed")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "refs": digest(refs),
        "sources": [READOUT, GRADED, PRED],
        "helpers": {
            **meta["helpers"],
            **old["helpers"],
            **signature(
                (
                    "read_gather_order",
                    "grade_visual_gather_votes",
                    "grade_program_peers",
                    "paired_controls",
                    "score_rule_recovery",
                )
            ),
        },
    }

    def sig(name):
        return [f[name] for f in (df, lf, pf, zf, af)]

    if published:
        recorded, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if recorded != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive drift")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed summary")
        print("Reproduced gather-order scores and pairings")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        d = checked(draw, df, i)
        b = checked(lookup, lf, i)
        z = checked(pred, zf, i)
        v = checked(prior, af, i)
        c = cases[i - 1]
        if (
            v["input"][:3] != [df[name], lf[name], pf[name]]
            or z["input"] != [df[name], pf[name]]
            or d["design"] != c["design_id"]
            or b["input"] != df[name]
        ):
            raise ValueError("Changed case")
        r = assess(
            texts[i - 1], d["drawings"]["program"], b, z, v, targets[c["garment_id"]]
        )
        return {"input": sig(name), **r}

    rows = archive(out, stamp, first, evaluate, tables)
    if not first:
        for k in tables(rows):
            print(k, digest(out / "all" / k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        ap.add_argument(k, type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
