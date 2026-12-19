"""Recheck every listed structural realization and grade the two blind readers."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_bundle_counts import DRAW, GRADE, decode, vocabulary
from boundary_bundles import compile_actions
from bundle_covers import BRANCHES, SPEC, TEMPS
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_switch_margin import evaluate
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_panel_rebalance import ORIGINAL

LOCK = "ba6f4083088deb2a018acbad412b33c5b75f475c1f3fff45d39dd3a64cc6683a"
ARMS = tuple(k + str(t) for k in BRANCHES for t in TEMPS)
STRATA = {**SUPPORT, "matched_set": 21, "wrong_total": 16}
METRICS = ("both", "incidence", "oriented", "exact", "kind", "donor", "full")


def counts(v):
    return tuple(sorted((k, len(b)) for k, b in v.items() if len(k) == 2 and b))


def neighbors(key):
    return {k for k, _ in key if k[0] != k[1]}


def support(row, branch, keys, vocab, truth):
    sizes, links = truth
    target = tuple(
        sorted(Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in links).items())
    )
    q = row["search"][branch]
    orig = row["plans"]["original"]
    base = tuple(orig["picks"])
    start = counts(decode(keys, vocab, orig))
    correct = set(orig["slots"]) == set(sizes)
    assignments = defaultdict(dict)
    anon = {}
    for entry in q["menu"]:
        pick = list(base)
        for g, t in entry["moves"]:
            if pick[g] != base[g] or not 0 <= t < len(vocab[g]):
                raise ValueError("Invalid move")
            pick[g] = t
        chosen = {k: v[j] for k, v, j in zip(keys, vocab, pick, strict=True) if j}
        actions = compile_actions(chosen)
        key = counts(chosen)
        if (
            sorted(k[0] for k in chosen if len(k) == 1) != orig["slots"]
            or branch == "fixed"
            and neighbors(key) != neighbors(start)
        ):
            raise ValueError("Different domain")
        if key not in anon:
            anon[key] = int(
                len(sizes) == len(orig["slots"])
                and sum(v for k, v in key) == len(links)
                and tally({"actions": actions}, truth, None)["incidence"]
            )
        cost = entry["cost"]
        if not 0 <= cost < math.inf:
            raise ValueError("Bad regret")
        assignments[key][tuple(pick)] = cost
    if not (
        sum(map(len, assignments.values())) == q["n"] == len(q["menu"])
        and len(assignments) == q["graphs"]
        and assignments[start][base] == 0
    ):
        raise ValueError("Changed support")
    result = {
        "candidates": q["n"],
        "graphs": q["graphs"],
        "ambiguous": int(q["graphs"] > 1),
        "invalid": q["invalid"],
        "named_support": int(correct and target in assignments),
        "named_original": int(correct and target == start),
        "graph_support": max(anon.values()),
        "possible_total": int(
            any(sum(m for _, m in k) == len(links) for k in assignments)
        ),
        **{s: int(q["stop"] == s) for s in ("limit", "budget", "exhausted")},
    }
    for t in TEMPS:
        v = row["plans"][branch + str(t)]
        hit = counts(decode(keys, vocab, v))
        masses = {
            k: math.fsum(math.exp(-d / t) for d in a.values())
            for k, a in assignments.items()
        }
        d = assignments[hit][tuple(v["picks"])]
        if (
            masses[hit] != max(masses.values())
            or d != min(assignments[hit].values())
            or (masses[hit] == masses[start] and tuple(v["picks"]) != base)
        ):
            raise ValueError("Wrong graph selection")
        result["changed" + str(t)] = int(hit != start)
        result["named" + str(t)] = int(correct and hit == target)
    return result


def tables(rows):
    main = []
    contrasts = []
    menus = []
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
        for b in BRANCHES:
            sub = [r["search"][b] for r in group]
            menus.append(
                {
                    "support": label,
                    "branch": b,
                    "n": len(group),
                    **{f: sum(s[f] for s in sub) for f in sub[0]},
                }
            )
    result = {"cover_vote_scores.csv": main, "cover_vote_menus.csv": menus}
    if contrasts:
        result["cover_vote_effects.csv"] = contrasts
    return result


def passes(t):
    s = {(r["support"], r["method"]): r for r in t}
    return s["novel", "open1"]["incidence"] >= s["novel", "original"][
        "incidence"
    ] + 2 and all(
        s["all", "open1"][k] >= s["all", "original"][k] for k in ("incidence", "full")
    )


def run(root, paired, refs, first, published):
    private(root)
    src = root / "cover_votes"
    grade = root / "panel_rebalance_grade"
    m, df = inputs(src, "all", "plan_cover_votes")
    a, gf = inputs(grade, "all", "grade_panel_rebalance")
    bank = root / "typed_fit/all/done.json"
    if not (
        digest(bank) == ORIGINAL
        and digest(src / "all/done.json") == LOCK
        and digest(grade / "all/done.json") == GRADE
        and m["paired"] == a["paired"] == digest(paired / "paired.json")
        and m["sources"][0] == DRAW == a["inputs"]["panel_rebalance_draw"]
        and a["refs"] == digest(refs)
        and m["plan"] == digest(SPEC)
    ):
        raise ValueError("Changed sources")
    keys, vocab = vocabulary(read(bank))
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [LOCK, GRADE],
        "plan": m["plan"],
        "helpers": {
            **m["helpers"],
            **a["helpers"],
            **signature(
                ("grade_panel_rebalance", "plan_cover_votes", "summarize_visual_mates")
            ),
        },
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        r = checked(src, df, i)
        old = checked(grade, gf, i)
        if old["input"]["panel_rebalance_draw"] != r["input"]:
            raise ValueError("Different draw")
        ref = truth[i - 1]
        target = structure(json.loads(ref["geometry_text"]))
        v = evaluate(r, old, None, ref)
        if v["scores"]["original"] != old["scores"]["typed"]:
            raise ValueError("Different incumbent")
        matched = bool(old["novel"] and old["roster"]["typed"]["final"])
        wrong = matched and not old["scores"]["typed"]["both"]
        search = {b: support(r, b, keys, vocab, target) for b in BRANCHES}
        rows.append(
            {
                "rank": i,
                "input": [df[name], gf[name]],
                **v,
                "matched_set": matched,
                "wrong_total": wrong,
                "search": search,
            }
        )
    out = root / "cover_vote_grade"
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
        print("Gate", passes(t["cover_vote_scores.csv"]))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
