"""Compare single-amount visual rules using independent initial stitch correspondences."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_gather_order import READOUT
from grade_program_peers import study
from paired_controls import references
from paired_program_peers import archive, operations
from predict_interface_gather import NEW, PLAN
from predict_stitch_program import digest
from read_gather_order import ALL
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact

PREDICTED = "70976c15b2b64ea8bf798c552fc3bbae8da7f4d2b7973e62914c3c2c72a2d8b9"
PREVIOUS = "6758e43a0b9c3c1fb9fae7b141291d2d17eb56eb23f0792f613155ccbd76a0cf"
METHODS = (*ALL, *NEW)
LEVELS = ("all", "single", "multi")


def summarize(events, complete, n):
    totals = Counter()
    scores = {m: Counter() for m in METHODS}
    groups = defaultdict(list)
    for e in events:
        hits = e["hits"]
        totals["old"] += max(hits[m] for m in ALL)
        totals["union"] += max(hits.values())
        totals["perfect"] += int(e["directed"] or hits["emitted"])
        for m, c in scores.items():
            c["correct"] += hits[m]
            c["other"] += hits[m] * e["other"]
        if not e["directed"]:
            continue
        for m, c in scores.items():
            c["error"] += e["errors"][m]
        totals["directed"] += 1
        if e["other"]:
            groups[e["key"]].append(e)
    for k in ("old", "union", "perfect"):
        totals[k + "_full"] = int(complete and totals[k] == n)
    for m, c in scores.items():
        c["full_rule"] = int(complete and c["correct"] == n)
    for group in groups.values():
        for level in ("all", "multi" if group[0]["size"] > 1 else "single"):
            totals[level + "_interfaces"] += 1
            totals[level + "_supported"] += int(group[0]["support"] >= 10)
            totals[level + "_seams"] += len(group)
            for m, c in scores.items():
                c[level + "_success"] += int(all(e["hits"][m] for e in group))
                c[level + "_hits"] += sum(e["hits"][m] for e in group)
                c[level + "_error"] += sum(e["errors"][m] for e in group)
    return totals, scores


def assess(text, item, b, old, pred, prev, ref):
    labels = expected(*reference(ref))
    plans = pred["plans"]
    if plans.keys() != old["plans"].keys():
        raise ValueError("Gather coverage")
    events = []
    if "invalid" not in item:
        ops = {pair(*op[1:3]): op for op in operations(item, "emitted")}
        if set(plans) != {compact(k) for k, op in ops.items() if op[0] == "gather"}:
            raise ValueError("Missing predictions")
        for (a, d, _), link in zip(
            json.loads(text)["stitches"], b["proof"]["program"]["initial"], strict=True
        ):
            if link["source"] == "unmatched":
                continue
            if link["source"] != "gt_match":
                raise ValueError("Unknown correspondence")
            u, v = link["gt"]
            t, donor, value, length = labels[pair(u, v)]
            right = tuple(a if tuple(u) == donor else d)
            op = ops[pair(a, d)]
            k = compact(pair(a, d))
            p = plans.get(k)
            directed = t == "gather" and op[0] == "gather" and tuple(op[1]) == right
            other = t == "gather" and abs(value - 1.1) > 1e-6
            if p and (p["key"] != [op[1][0], op[2][0]] or p["raw"] != op[3]):
                raise ValueError("Wrong directed panel pair")
            nums = {**old["plans"][k]["values"], **p["values"]} if p else {}
            hits = {}
            errors = {}
            for m in METHODS:
                cmd = [*op[:3], nums[m]] if p else op
                hits[m] = agreement(t, value, length, cmd, right).get("three", 0)
                if directed:
                    errors[m] = abs(cmd[3] - value) * length / value
            events.append(
                {
                    "key": tuple(p["key"]) if p else None,
                    "size": p["size"] if p else 0,
                    "support": p["support"] if p else 0,
                    "hits": hits,
                    "errors": errors,
                    "directed": directed,
                    "other": other,
                }
            )
    totals, scores = summarize(events, prev["complete"], len(labels))
    check_previous(events, totals, scores, prev)
    info = {
        k: prev[k]
        for k in ("nonmodal", "complete_other", "complete", "novel", "rejected")
    }
    return {**info, "totals": totals, "scores": scores, "events": events}


def check_previous(events, totals, scores, prev):
    # The old Counter omits fields that were never incremented on empty maps.
    if (
        len(events) != prev["totals"].get("matched", 0)
        or totals["old_full"] != prev["totals"]["any_full"]
        or totals["perfect_full"] != prev["totals"]["perfect_numbers_full"]
        or totals["all_seams"] != prev["totals"].get("oriented_other", 0)
    ):
        raise ValueError("Original coverage mismatch")
    for m in ALL:
        if any(
            scores[m][k] != prev["scores"][m].get(k, 0)
            for k in ("correct", "other", "full_rule")
        ):
            raise ValueError("Old score changed")


def intervals(rows):
    rng = np.random.default_rng(1212)
    n = len(rows)
    w = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    records = []
    for m in ("image", "prior", "rotate", "emitted", "center"):
        for k in ("other", "all_success", "full_rule", "nonmodal_full"):
            f = "full_rule" if k == "nonmodal_full" else k
            diff = np.array(
                [
                    (r["scores"]["shared"].get(f, 0) - r["scores"][m].get(f, 0))
                    * (int(r["nonmodal"]) if k == "nonmodal_full" else 1)
                    for r in rows
                ],
                float,
            )
            lo, hi = np.percentile(w @ diff, [2.5, 97.5])
            records.append(
                {
                    "vs": m,
                    "metric": k,
                    "positive_designs": int(sum(diff > 0)),
                    "negative_designs": int(sum(diff < 0)),
                    "delta": int(diff.sum()),
                    "lo": round(float(lo), 3),
                    "hi": round(float(hi), 3),
                }
            )
    return records


def tables(rows):
    scores = []
    coverage = []
    for key, n in (
        ("all", 500),
        ("nonmodal", 303),
        ("complete_other", 37),
        ("novel", 42),
    ):
        g = [r for r in rows if key == "all" or r[key]]
        if len(g) != n:
            raise ValueError("Wrong cohort")
        t = Counter()
        for r in g:
            t.update(r["totals"])
        coverage.append(
            {
                "subset": key,
                "n": n,
                "rejected": sum(r["rejected"] for r in g),
                "complete": sum(r["complete"] for r in g),
                **{
                    k: t[k]
                    for k in ("old_full", "union_full", "perfect_full", "directed")
                },
            }
        )
        for m in METHODS:
            c = Counter()
            for r in g:
                c.update(r["scores"][m])
            if c["other"] != c["all_hits"]:
                raise ValueError("Mismatched hit totals")
            for level in LEVELS:
                d = t[level + "_seams"]
                scores.append(
                    {
                        "subset": key,
                        "method": m,
                        "level": level,
                        "n": n,
                        "full_rule": c["full_rule"] if level == "all" else "",
                        "correct": c["correct"] if level == "all" else "",
                        "mae_um": round(1000 * c["error"] / t["directed"])
                        if level == "all" and t["directed"]
                        else "",
                        "directed_other": d,
                        "hits": c[level + "_hits"],
                        "other_um": round(1000 * c[level + "_error"] / d) if d else "",
                        "groups": t[level + "_interfaces"],
                        "supported": t[level + "_supported"],
                        "success": c[level + "_success"],
                    }
                )
    idx = {(r["subset"], r["method"]): r for r in scores if r["level"] == "all"}
    shared = idx["all", "shared"]
    gate = (
        all(
            shared["hits"] > idx["all", m]["hits"] for m in ("image", "prior", "rotate")
        )
        and shared["full_rule"] >= idx["all", "image"]["full_rule"]
        and idx["nonmodal", "shared"]["full_rule"]
        >= idx["nonmodal", "image"]["full_rule"] + 2
    )
    gain = coverage[1]["union_full"] - coverage[1]["old_full"]
    return {
        "interface_scores.csv": scores,
        "interface_coverage.csv": coverage,
        "interface_effects.csv": intervals(rows),
        "interface_decision.csv": [
            {
                "project": int(gate),
                "extra_nonmodal_union": gain,
                "stop_amount_only": int(not gate and gain < 5),
            }
        ],
    }


def run(val, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(val, refs, draw, lookup)
    old = root / "gather_order"
    prev = root / "gather_order_grade"
    pred = root / "interface_gather"
    out = root / "interface_grade"
    _, of = inputs(old, "all", "read_gather_order")
    history, hf = inputs(prev, "all", "grade_gather_order")
    meta, pf = inputs(pred, "all", "predict_interface_gather")
    if (
        any(
            digest(d / "all/done.json") != h
            for d, h in ((old, READOUT), (prev, PREVIOUS), (pred, PREDICTED))
        )
        or meta["plan"] != digest(PLAN)
        or history["refs"] != digest(refs)
    ):
        raise ValueError("Unexpected archive")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "source": [READOUT, PREVIOUS, PREDICTED],
        "refs": digest(refs),
        "helpers": {
            **history["helpers"],
            **meta["helpers"],
            **signature(
                (
                    "predict_interface_gather",
                    "trace_paired_policy_disagreement",
                    "grade_gather_order",
                    "score_rule_recovery",
                )
            ),
        },
    }

    def sig(name):
        return [f[name] for f in (df, lf, of, hf, pf)]

    if published:
        recorded, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if recorded != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Changed scores")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced all interface tables")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def one(i, name):
        d = checked(draw, df, i)
        b = checked(lookup, lf, i)
        z = checked(old, of, i)
        p = checked(pred, pf, i)
        h = checked(prev, hf, i)
        c = cases[i - 1]
        if (
            d["design"] != c["design_id"]
            or b["input"] != df[name]
            or p["input"] != [of[name], z["input"][1]]
            or h["input"][:4] != [df[name], lf[name], z["input"][1], of[name]]
        ):
            raise ValueError("Case mismatch")
        return {
            "input": sig(name),
            **assess(
                texts[i - 1],
                d["drawings"]["program"],
                b,
                z,
                p,
                h,
                targets[c["garment_id"]],
            ),
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
