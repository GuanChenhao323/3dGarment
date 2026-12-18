"""Verify every restricted assignment and separate fixed questions from oracle choice."""

import argparse
import json
from pathlib import Path

from audit_design_cues import select, target_counts
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_caption_blocks import sparse
from plan_conditional_links import PILOT, private
from plan_known_counts import (
    GRADE,
    GROUPS,
    PANEL,
    SEAM,
    SPEC,
    TESTS,
    Constrained,
    score,
    sources,
)
from predict_stitch_program import digest
from probe_design_cues import KINDS, REGIONS, WIDTH, counts
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

FAMILIES = ("joint", *GROUPS)
ERRORS = ("infeasible", "limit", "compile")


def individual(row, src, grade, cue, t, model):
    truth = target_counts(t)
    if not (
        truth == grade["truth"]
        and all(
            row[k] == grade[k] for k in ("tag", "available", "any_graph", "excluded")
        )
    ):
        raise ValueError("Mismatched label")
    v = src["plans"]["joint"]
    obj = model.costs(src["joint"])
    base = counts(sparse(model.table, v))
    if base != cue["offered"]["joint"]:
        raise ValueError("Changed image model")
    scores = row["outcomes"]
    if scores["joint"] != score(v, t, v["actions"]):
        raise ValueError("Changed original")
    failures = {}
    for k, ids in TESTS.items():
        if k not in row["assignments"]:
            if not (
                scores[k] == scores["joint"] and all(base[j] == truth[j] for j in ids)
            ):
                raise ValueError("Bad reuse")
            continue
        if all(base[j] == truth[j] for j in ids):
            raise ValueError("Unneeded query")
        x = row["assignments"][k]
        if "failure" in x:
            failures[k] = x["failure"]
            if failures[k] not in ERRORS:
                raise ValueError("Unknown failure")
        else:
            if (
                x != model.unpack(model.offsets[:-1] + x["picks"], *obj)
                or x["fine"] + 1.0e-5 < v["regret"]
            ):
                raise ValueError("Corrupt cost")
            z = counts(sparse(model.table, x))
            if any(z[j] != truth[j] for j in ids):
                raise ValueError("Incorrect intervention")
        if score(x, t, v["actions"]) != scores[k]:
            raise ValueError("Different graph")
    wins = [
        j
        for j in range(WIDTH)
        if scores[str(j)]["incidence"] and not scores["joint"]["incidence"]
    ]
    flag = cue["estimates"]["both"]["flag"]
    known = None
    if flag and flag["value"] == truth[flag["question"]]:
        known = flag["question"]
    return {
        k: row[k] for k in ("tag", "available", "any_graph", "excluded", "outcomes")
    } | {
        "wins": wins,
        "failures": failures,
        "known": known,
        "changed": list(row["assignments"]),
    }


def describe(g, key):
    v = [r["outcomes"][key] for r in g]
    a = [r["outcomes"]["joint"]["incidence"] for r in g]
    return {
        m: sum(z[m] for z in v)
        for m in (
            "valid",
            "panels",
            "stitches",
            "both",
            "incidence",
            "oriented",
            "exact",
        )
    } | dict(
        solved=sum(key in r["changed"] for r in g),
        gain=sum(y["incidence"] and not x for x, y in zip(a, v, strict=True)),
        loss=sum(x and not y["incidence"] for x, y in zip(a, v, strict=True)),
        **{e: sum(r["failures"].get(key) == e for r in g) for e in ERRORS},
    )


def opportunities(g):
    original = sum(r["outcomes"]["joint"]["incidence"] for r in g)
    any_gain = sum(bool(r["wins"]) for r in g)

    def reach(options):
        return sum(bool(set(r["wins"]).intersection(options)) for r in g)

    return {
        "original": original,
        "one": original + any_gain,
        "one_gain": any_gain,
        "panel_gain": reach(PANEL),
        "seam_gain": reach(SEAM),
        "missing_gain": sum(
            bool(set(r["wins"]).intersection(r["excluded"])) for r in g
        ),
        "known": sum(r["known"] is not None for r in g),
        "known_gain": sum(r["known"] in r["wins"] for r in g),
        "all_only": sum(
            r["outcomes"]["all"]["incidence"]
            and not (r["wins"] or r["outcomes"]["joint"]["incidence"])
            for r in g
        ),
        "single_only": sum(
            bool(r["wins"]) and not r["outcomes"]["all"]["incidence"] for r in g
        ),
        "attempts": sum(len(r["changed"]) for r in g),
        "errors": sum(len(r["failures"]) for r in g),
    }


def tables(rows):
    base = []
    singles = []
    union = []
    gate = None
    for tag, g in select(rows):
        info = {"support": tag, "n": len(g)}
        opp = opportunities(g)
        union.append({**info, **opp})
        for k in FAMILIES:
            d = describe(g, k)
            if d["incidence"] != opp["original"] + d["gain"] - d["loss"]:
                raise ValueError("Wrong tally")
            base.append({**info, "method": k, **d})
        if tag not in ("all", "novel", "miss"):
            continue
        best = 0
        for j in range(WIDTH):
            d = describe(g, str(j))
            singles.append(
                {**info, "region": REGIONS[j // 4], "kind": KINDS[j % 4], **d}
            )
            best = max(best, d["gain"])
        if tag == "miss":
            together = describe(g, "all")["incidence"]
            half = 2 * opp["one_gain"] >= len(g)
            gate = {
                "single": opp["one_gain"],
                "joint": together,
                "best": best,
                "concentrated": int(half and 2 * best >= opp["one_gain"]),
                "pairs": int(not half and 2 * together >= len(g)),
                "support": int(not half and 2 * together < len(g)),
            }
    return {
        "known_sets.csv": base,
        "known_questions.csv": singles,
        "known_union.csv": union,
        "known_decision.csv": [gate],
    }


def run(root, paired, refs, first, published):
    private(root)
    p, q, u, _, f, g, h, vocab = sources(root)
    z = root / "known_counts"
    out = root / "known_counts_grade"
    m, ff = inputs(z, "all", "plan_known_counts")
    if not (
        m["grade"] == GRADE and m["spec"] == digest(SPEC) and m["refs"] == digest(refs)
    ):
        raise ValueError("Wrong data")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "plan_known_counts",
                    "audit_design_cues",
                    "score_coupled_images",
                    "marginal_draw",
                    "check_plan_evidence",
                )
            ),
        },
        "plans": digest(z / "all/done.json"),
        "grade": GRADE,
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Metadata changed")
    model = Constrained(vocab)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = checked(z, ff, i)
        if row["input"] != [f[name], g[name], h[name]]:
            raise ValueError("Case drift")
        t = structure(json.loads(truth[i - 1]["geometry_text"]))
        checks = individual(
            row, checked(p, f, i), checked(q, g, i), checked(u, h, i), t, model
        )
        r = dict(rank=i, input=ff[name], **checks)
        if published and checked(out, idx, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Publication changed")
        rows.append(r)
    reports = {} if first else tables(rows)
    if published:
        for k, v in reports.items():
            if (
                not render(v)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed aggregates")
    else:
        seal(out, meta, rows, first, reports)
    for k in reports:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
