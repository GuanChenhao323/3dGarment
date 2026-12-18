"""Summarize equal-budget pairs and cases where all regional information falls short."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import private
from plan_paired_counts import AUDIT, PAIRS, SPEC
from predict_stitch_program import digest
from probe_design_cues import KINDS, REGIONS


def analyze(r):
    if len(r["results"]) != len(PAIRS):
        raise ValueError("Lost combinations")
    base = r["base"]["incidence"]
    one = int(bool(base or r["single"]))
    all_counts = r["together"]["incidence"]
    first_exact = int(bool(r["base"]["exact"] or any(r["singles"])))
    exact = first_exact
    flags = set()
    new = bad = higher = 0
    for (a, b), (owner, valid, g, oriented, s) in zip(PAIRS, r["results"], strict=True):
        if not s <= oriented <= g <= valid or (owner is not None and not valid):
            raise ValueError("Invalid grade")
        bad += 1 - valid
        new += int(owner is None)
        exact = max(exact, s)
        if not g or one:
            continue
        if owner is not None:
            raise ValueError("Unexpected single recovery")
        higher += 1
        panel = int(a % 4 == 0) + int(b % 4 == 0)
        flags.add(("seam", "mixed", "panel")[panel])
        flags.add("local" if a // 4 == b // 4 else "across")
        mismatch = sum(r["answers"][j] != r["original"][j] for j in (a, b))
        if not mismatch:
            raise ValueError("Unnecessary reoptimization")
        flags.add("two_changes" if mismatch == 2 else "protected")
    if new != len(r["new"]):
        raise ValueError("Missing optimization")
    pair = int(bool(one or higher))
    amb = r["ambiguity"]
    return dict(
        base=base,
        one=one,
        pair=pair,
        added=pair - one,
        **{
            k: int(k in flags)
            for k in (
                "seam",
                "mixed",
                "panel",
                "local",
                "across",
                "two_changes",
                "protected",
            )
        },
        together=all_counts,
        all_only=int(all_counts and not pair),
        pair_only=int(pair and not all_counts),
        exact_one=first_exact,
        exact_pair=exact,
        exact_together=r["together"]["exact"],
        solved=new,
        failed=bad,
        supported_miss=int(not all_counts and amb["target_menu"]),
        same_panels_miss=int(not all_counts and amb["panels"]),
        diff_links_miss=int(not all_counts and amb["incidence_changes"] > 0),
    )


def name(j):
    return REGIONS[j // 4] + "_" + KINDS[j % 4]


def tables(rows):
    summary = []
    best = []
    for tag, n in (("novel", 42), ("miss", 18)):
        g = [r for r in rows if tag == "novel" or r["miss"]]
        if len(g) != n:
            raise ValueError("Wrong cohort")
        parts = [analyze(r) for r in g]
        info = {"support": tag, "n": n}
        summary.append({**info, **{k: sum(v[k] for v in parts) for k in parts[0]}})
        tests = []
        for j, (a, b) in enumerate(PAIRS):
            counts = [r["results"][j][2] for r in g]
            tests.append(
                dict(
                    **info,
                    first=name(a),
                    second=name(b),
                    hits=sum(counts),
                    gain=sum(
                        not r["base"]["incidence"] and y
                        for y, r in zip(counts, g, strict=True)
                    ),
                    loss=sum(
                        r["base"]["incidence"] and not y
                        for y, r in zip(counts, g, strict=True)
                    ),
                    exact=sum(r["results"][j][4] for r in g),
                )
            )
        top = max(x["hits"] for x in tests)
        winners = [x for x in tests if x["hits"] == top]
        best.append({**winners[0], "ties": len(winners)})
    return {"pairedcounts_summary.csv": summary, "pairedcounts_best.csv": best}


def run(root, published):
    private(root)
    p = root / "paired_counts"
    m, f = inputs(p, "all", "plan_paired_counts")
    if m["spec"] != digest(SPEC) or m["grade"] != AUDIT:
        raise ValueError("Changed stage")
    rows = [checked(p, f, i) for i in range(1, 501) if f"case_{i:03d}.json" in f]
    reports = tables(rows)
    out = root / "paired_count_tables"
    out.mkdir(exist_ok=True)
    for k, v in reports.items():
        b = render(v)
        dst = out / k
        if not dst.exists() and not published:
            with dst.open("xb") as stream:
                stream.write(b)
        if b != dst.read_bytes() or (
            published and b != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Conflicting result")
        print(k, digest(dst))
        print(b.decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
