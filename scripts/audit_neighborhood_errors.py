"""Privileged diagnostic only. Does the local training context contain the needed rule?"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from action_lookup import vote
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from read_seam_neighborhoods import change, decode, features, train
from score_coupled_images import cohort
from score_rule_recovery import expected, materialize
from score_seam_neighborhoods import ROOTS
from score_stitch_program import reference
from seam_fragments import signature

KINDS = ("seam_equal", "ease", "gather")
REASONS = (
    "hit",
    "tie",
    "missing",
    "no_kind",
    "no_side",
    "no_amount",
    "off_median",
    "wrong_vote",
)


def pool(tables, keys, omit, cache):
    for j in (2, 1):
        key, flip, tied = keys[j]
        ident = j, key, omit
        if ident not in cache:
            items = [p for g, p, _ in tables[j].get(key, ()) if g != omit]
            values = {}
            for k, x in items:
                values.setdefault(k, []).append(x)
            mid = {k: median(v) for k, v in values.items()}
            cache[ident] = (
                len(items),
                vote(items),
                mid,
                {k: sorted(set(v)) for k, v in values.items()},
            )
        n, decision, mid, values = cache[ident]
        if j == 1 or n >= 5:
            if tied and n:
                raise ValueError("Unresolved symmetric key in pool")
            return flip, tied, n, decision, mid, values
    raise ValueError("No fallback")


def explain(kind, side, value, length, code, state):
    flip, tied, n, decision, mid, values = state
    if decode(decision, flip) != code:
        raise ValueError("Vote differs from frozen reader")
    k = change(0 if kind == "seam_equal" else (1 if kind == "ease" else 3) + side, flip)

    def close(x):
        if k == 0:
            return True
        amount = decode((k, x), flip)[2]
        return abs(amount - value) * length / ((kind == "ease") + value) <= 3

    if decision[0] == k and close(decision[1]):
        return "hit"
    if tied:
        return "tie"
    if not n:
        return "missing"
    if k not in values:
        return "no_side" if k and change(k, 1) in values else "no_kind"
    if close(mid[k]):
        return "wrong_vote"
    return "off_median" if any(close(x) for x in values[k]) else "no_amount"


def grade(ref, data, t, stats, tables, cache):
    truth = expected(*reference(ref))
    item = data[-1]
    out = []
    if item["result"]:
        _, tr = materialize(*data[:7])
        group, s, slots = features(t)
        if group != item["group"] or s != item["stitches"]:
            raise ValueError("Changed topology")
        links = tr["separate"]["correspondence"]
        codes = item["result"]["excluded"]["neighbor"]["rules"]["program"]
        for j, (link, code, (_, keys)) in enumerate(
            zip(links, codes, slots, strict=True)
        ):
            if link["source"] == "unmatched":
                continue
            a, b = link["gt"]
            kind, donor, value, length = truth[pair(a, b)]
            side = int(tuple(a) != donor)
            state = pool(tables, keys, group, cache)
            reason = explain(kind, side, value, length, code, state)
            out.append(
                {"stitch": j, "kind": kind, "reason": reason, "observations": state[2]}
            )
    if (
        len(out) != stats["matched"]
        or sum(r["reason"] == "hit" for r in out) != stats["correct"]
    ):
        raise ValueError("Instruction classification changed")
    return out


def report(rows):
    table = []
    for tag, seq in (
        ("all", rows),
        ("complete", [r for r in rows if r["complete"]]),
        ("new_output", [r for r in rows if r["new"]]),
    ):
        if not seq:
            continue
        for k in ("all", *KINDS):
            by_design = [
                Counter(r["reason"] for r in x["errors"] if k in ("all", r["kind"]))
                for x in seq
            ]
            z = sum(by_design, Counter())
            table.append(
                {
                    "support": tag,
                    "n": len(seq),
                    "kind": k,
                    "matched": sum(z.values()),
                    **{m: z[m] for m in REASONS},
                    **{
                        "with_" + m: sum(bool(c[m]) for c in by_design)
                        for m in REASONS[1:]
                    },
                    "full_current": sum(
                        x["complete"] and set(c) <= {"hit"}
                        for x, c in zip(seq, by_design, strict=True)
                    ),
                    "full_role_oracle": sum(
                        x["complete"] and set(c) <= {"hit", "wrong_vote"}
                        for x, c in zip(seq, by_design, strict=True)
                    ),
                    "full_candidate_oracle": sum(
                        x["complete"] and set(c) <= {"hit", "wrong_vote", "off_median"}
                        for x, c in zip(seq, by_design, strict=True)
                    ),
                }
            )
    return {"errors.csv": table}


def run(data, pred, paired, refs, roots, grade_root, out, first):
    gm, gh = inputs(grade_root, "all", "score_seam_neighborhoods")
    _, ph = inputs(pred, "all", "predict_completed_pairs")
    meta, locks = zip(
        *(inputs(r, "all", k) for r, k in zip(roots, ROOTS, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or gm["refs"] != digest(refs)
        or gm["inputs"] != [digest(r / "all/done.json") for r in roots]
        or meta[-1]["training"] != digest(data / "protocol.json")
        or meta[-1]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    ("score_seam_neighborhoods", "action_lookup", "draw_live_address")
                ),
            },
            "grade": digest(grade_root / "all/done.json"),
            "pred": digest(pred / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "audit_neighborhood_errors")[1]
    tables, _ = train(data)
    cache = {}
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        seq = [checked(r, h, i) for r, h in zip(roots, locks, strict=True)]
        old = checked(grade_root, gh, i)
        if old["input"] != [h[f] for h in locks] or seq[-1]["input"][0] != ph[f]:
            raise ValueError("Different address")
        stats = old["scores"]["excluded"]["neighbor"]["program"]
        t = selected(checked(pred, ph, i)["plain"])
        row = {
            "rank": i,
            "source": stamp,
            "input": gh[f],
            "complete": stats["complete"],
            "new": old["omitted"] == 0,
            "errors": grade(ref, seq, t, stats, tables, cache),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "pred", "paired", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("grade_root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
