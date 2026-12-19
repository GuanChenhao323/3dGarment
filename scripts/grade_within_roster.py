"""Check frozen choices and compare with counts supplied for diagnosis only."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from audit_bundle_counts import decode, vocabulary
from bound_cover_scores import GRADE
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_cover_votes import METRICS, STRATA, counts
from grade_switch_margin import evaluate
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from select_within_roster import ARMS, MENU, SPEC, categories
from stitch_topology import structure
from summarize_visual_mates import interval
from train_panel_rebalance import ORIGINAL

LOCK = "eda8acebd153693011b9d777097ed4a3b8d42b239ae6f14cfd9af650b3e08b0d"


def compare(truth, r, old, keys, vocab, lookup):
    panels, links = truth
    original = r["plans"]["original"]
    matches = set(panels) == set(original["slots"])
    target = Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in links)
    plans = {k: dict(counts(decode(keys, vocab, v))) for k, v in r["plans"].items()}
    base = plans["original"]
    flags = old["search"]["open"]
    if bool(flags["named_original"]) != (matches and target == base):
        raise ValueError("Wrong roster")
    if not matches or target == base:
        return None
    if not set(target) <= set(keys):
        raise ValueError("Missing pair")
    pairs = [
        (m[target[keys[g]]], m[base.get(keys[g], 0)])
        for g, m in lookup.items()
        if target[keys[g]] != base.get(keys[g], 0)
    ]
    if not pairs:
        raise ValueError("No contrast")
    detail = {}
    for k in ARMS:
        z = r["pred"][k]
        margin = math.fsum(z[t] - z[b] for t, b in pairs)
        win = int(margin > 1e-10)
        hit = int(plans[k] == target)
        if hit and not (flags["named_support"] and win):
            raise ValueError("Unexpected recovery")
        detail[k] = {
            "win": win,
            "tie": int(abs(margin) <= 1e-10),
            "hit": hit,
            "margin": margin,
        }
    return {"listed": flags["named_support"], "detail": detail}


def tables(rows):
    main = []
    contrasts = []
    diagnostics = []
    for label, n in STRATA.items():
        group = [r for r in rows if label == "all" or r[label]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Lost inputs")
        if not group:
            continue
        for k in ("original", *ARMS):
            sub = [r["scores"][k] for r in group]
            main.append(
                {
                    "support": label,
                    "method": k,
                    "n": len(group),
                    "no_train_set": sum(r["distance"] > 0 for r in group),
                    "changed": sum(r["changed"][k] for r in group),
                    **{f: sum(s[f] for s in sub) for f in sub[0]},
                }
            )
            if k == "original" or len(rows) < 500:
                continue
            z = np.array(
                [
                    [r["scores"][k][f] - r["scores"]["original"][f] for f in METRICS]
                    for r in group
                ]
            )
            for m, v, (mean, lo, hi) in zip(METRICS, z.T, interval(z), strict=True):
                contrasts.append(
                    {
                        "support": label,
                        "method": k,
                        "metric": m,
                        "gain": int((v > 0).sum()),
                        "loss": int((v < 0).sum()),
                        "ppm": mean,
                        "lo": lo,
                        "hi": hi,
                    }
                )
        for subset in ("errors", "no_train_set", "listed", "absent"):
            seq = [
                r["comparison"]
                for r in group
                if r["comparison"] is not None
                and {
                    "errors": True,
                    "no_train_set": r["distance"] > 0,
                    "listed": bool(r["comparison"]["listed"]),
                    "absent": not r["comparison"]["listed"],
                }[subset]
            ]
            for k in ARMS:
                d = [r["detail"][k] for r in seq]
                v = [r["detail"][k]["win"] - r["detail"]["prior"]["win"] for r in seq]
                diagnostics.append(
                    {
                        "support": label,
                        "subset": subset,
                        "method": k,
                        "errors": len(seq),
                        "wins": sum(t["win"] for t in d),
                        "ties": sum(t["tie"] for t in d),
                        "gain": sum(x > 0 for x in v),
                        "loss": sum(x < 0 for x in v),
                        "selected": sum(t["hit"] for t in d),
                    }
                )
    result = {"within_scores.csv": main, "within_contrasts.csv": diagnostics}
    if contrasts:
        result["within_effects.csv"] = contrasts
    return result


def gates(t):
    s = {(r["support"], r["method"]): r for r in t["within_scores.csv"]}
    w = s["all", "within"]
    b = s["all", "original"]
    integrate = (
        s["novel", "within"]["incidence"] >= s["novel", "original"]["incidence"] + 2
        and w["full"] >= b["full"]
        and w["incidence"]
        >= max(
            b["incidence"],
            s["all", "pooled"]["incidence"],
            5 + s["all", "prior"]["incidence"],
            5 + s["all", "shuffle"]["incidence"],
        )
    )
    wins = {
        r["method"]: r["wins"]
        for r in t["within_contrasts.csv"]
        if r["support"] == "wrong_total"
        and r["subset"] == "errors"
        and r["errors"] == 16
    }
    return integrate, wins["within"] >= 8 and wins["within"] > wins["shuffle"]


def run(root, paired, refs, first, published):
    private(root)
    src = root / "within_roster"
    grade = root / "cover_vote_grade"
    m, df = inputs(src, "all", "select_within_roster")
    a, gf = inputs(grade, "all", "grade_cover_votes")
    bank = root / "typed_fit/all/done.json"
    if not (
        digest(bank) == ORIGINAL
        and digest(src / "all/done.json") == LOCK
        and digest(grade / "all/done.json") == GRADE
        and m["menu"] == a["sources"][0] == MENU
        and m["plan"] == digest(SPEC)
        and m["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Different experiment")
    keys, vocab = vocabulary(read(bank))
    lookup = categories(keys, vocab)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [LOCK, GRADE],
        "refs": digest(refs),
        "plan": digest(SPEC),
        "helpers": {
            **m["helpers"],
            **a["helpers"],
            **signature(
                (
                    "select_within_roster",
                    "grade_cover_votes",
                    "grade_switch_margin",
                    "bound_cover_scores",
                )
            ),
        },
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        r = checked(src, df, i)
        old = checked(grade, gf, i)
        if old["input"][0] != r["input"]:
            raise ValueError("Wrong candidate bank")
        ref = truth[i - 1]
        v = evaluate(r, old, None, ref)
        if v["scores"]["original"] != old["scores"]["original"]:
            raise ValueError("Control drift")
        comparison = compare(
            structure(json.loads(ref["geometry_text"])), r, old, keys, vocab, lookup
        )
        if old["wrong_total"] and comparison is None:
            raise ValueError("Missing error")
        base = r["plans"]["original"]["picks"]
        rows.append(
            {
                "rank": i,
                "input": [df[name], gf[name]],
                **v,
                "matched_set": old["matched_set"],
                "wrong_total": old["wrong_total"],
                "distance": r["distance"],
                "comparison": comparison,
                "changed": {k: int(q["picks"] != base) for k, q in r["plans"].items()},
            }
        )
    out = root / "within_grade"
    t = tables(rows)
    if not published:
        seal(out, stamp, rows, first, t)
    part = "first" if first else "all"
    meta, idx = inputs(out, part, Path(__file__).stem)
    if stamp != meta or any(
        checked(out, idx, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Changed grade")
    for k, data in t.items():
        p = out / part / k
        if (
            render(data) != p.read_bytes()
            or published
            and p.read_bytes() != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(p))
    if not first:
        print("Gate", gates(t))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
