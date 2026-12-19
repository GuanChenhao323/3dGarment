"""Test other seam evidence with the original independent correspondence."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_role_gains import LOCK as CROSS
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from conditional_stitch_lengths import PLAN
from draw_port_stream import checked
from grade_amount_margin import READERS, evaluate
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from project_stitch_addresses import ARMS, answers
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import study
from train_masked_seams import feature_bank

LOCK = "4ed46d60f6f1c9dbf75eaf8a20dd9ca371c63c154738b5069791b3d592c59f83"
WITNESS = "b784474ddd222d49e78a054b4bbf6ee1783c91c92f86c51c08e778eec684a448"
METHODS = ("contour", "conditional", "shuffle")


def oracle(options, sites, truth):
    chosen = []
    for group in zip(*options, strict=True):
        if any(op[:3] != group[0][:3] for op in group):
            raise ValueError("Role drift")
        key = pair(*group[0][1:3])

        def correct(op, key=key):
            return evaluate([op], {key: sites[key]}, truth, False)["hits"][2]

        chosen.append(max(group, key=correct))
    return evaluate(chosen, sites, truth, True)["full"][2]


def tables(rows):
    scores = []
    totals = []
    for arm in ARMS:
        for k in READERS:
            g = [r[arm][k] for r in rows]
            stats = {
                f: sum(t[f] for t in g)
                for f in (
                    "directed",
                    "named",
                    "eligible",
                    "informative",
                    "conditional_changed",
                    "shuffle_changed",
                )
            }
            chosen = [t for t in g if t["opportunity"]]
            totals.append(
                {
                    "drawing": arm,
                    "reader": k,
                    "n": len(g),
                    **stats,
                    "opportunities": len(chosen),
                    "selected_changed": sum(
                        bool(r["conditional_changed"]) for r in chosen
                    ),
                    "previous": sum(r["contour"]["full"][2] for r in chosen),
                    "current": sum(r["conditional"]["full"][2] for r in chosen),
                    "unchanged_miss": sum(
                        not r["conditional_changed"] and not r["contour"]["full"][2]
                        for r in chosen
                    ),
                    "changed_miss": sum(
                        bool(r["conditional_changed"])
                        and not r["conditional"]["full"][2]
                        for r in chosen
                    ),
                    "new_full": sum(
                        r["conditional"]["full"][2] > r["contour"]["full"][2]
                        for r in chosen
                    ),
                    "lost_full": sum(
                        r["conditional"]["full"][2] < r["contour"]["full"][2]
                        for r in chosen
                    ),
                    "any_stitch": sum(r["oracle"] for r in chosen),
                }
            )
            contrasts = []
            labels = []
            for b in ("contour", "shuffle"):
                for f in ("full", "hits"):
                    for i in range(3):
                        labels.append((b, f, i))
                        contrasts.append(
                            [t["conditional"][f][i] - t[b][f][i] for t in g]
                        )
            bounds = interval(np.array(contrasts, dtype=float).T)
            for (b, f, i), delta, (avg, lo, hi) in zip(
                labels, contrasts, bounds, strict=True
            ):
                scores.append(
                    {
                        "drawing": arm,
                        "reader": k,
                        "n": len(g),
                        "metric": f,
                        "mm": i + 1,
                        "control": b,
                        "matched": sum(t[b]["matched"] for t in g),
                        "original": sum(t[b][f][i] for t in g),
                        "conditional": sum(t["conditional"][f][i] for t in g),
                        "gained": sum(max(x, 0) for x in delta),
                        "lost": sum(max(-x, 0) for x in delta),
                        "difference_million": int(avg),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
    return {
        "conditional_lengths.csv": scores,
        "conditional_lengths_support.csv": totals,
    }


def run(val, refs, draw, look, root, first, published):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    cohort, prior, df, lf = study(val, refs, draw, look)
    src = root / "conditional_stitch_draw"
    parent = root / "number_witness"
    _, wi = inputs(parent, "all", "number_witness")
    cross = root / "continued_cross"
    m, idx = inputs(src, "all", "conditional_stitch_lengths")
    c, cs = inputs(cross, "all", "grade_continued_roles")
    if not (
        seal == DEVELOPMENT
        and cases == cohort
        and texts["program"] == prior
        and m["plan"] == digest(PLAN)
        and digest(parent / "all/done.json") == WITNESS
        and digest(src / "all/done.json") == LOCK
        and digest(cross / "all/done.json") == CROSS
    ):
        raise ValueError("Changed input")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [LOCK, CROSS, WITNESS],
        "refs": digest(refs),
        "helpers": {
            **m["helpers"],
            **c["helpers"],
            **signature(
                (
                    "conditional_stitch_lengths",
                    "number_witness",
                    "grade_amount_margin",
                    "summarize_visual_mates",
                    "score_rule_recovery",
                    "trace_paired_policy_disagreement",
                    "train_masked_seams",
                )
            ),
        },
    }
    targets = references(cases[:8] if first else cases, "val", refs)

    def one(i, name):
        pred = checked(src, idx, i)
        base = checked(look, lf, i)
        prev = checked(cross, cs, i)
        w = checked(parent, wi, i)
        if (
            not pred["drawing"] == base["input"] == df[name] == w["input"][0]
            or w["input"][1] != lf[name]
            or w["input"][3] != cs[name]
        ):
            raise ValueError("Unpaired input")
        truth = expected(*reference(targets[cases[i - 1]["garment_id"]]))
        result = {"input": [f[name] for f in (idx, lf, cs, wi)]}
        for arm, keys in (("geometry", "GC"), ("program", "PE")):
            q = pred[arm]
            result[arm] = {}
            sites = {}
            if not q["rejected"]:
                pairs = feature_bank(json.loads(texts[arm][i - 1]))[3]
                sites = {
                    pair(a, b): (a, link)
                    for (a, b, _), link in zip(
                        pairs, base["proof"][arm]["initial"], strict=True
                    )
                }
            for k, key in zip(READERS, keys, strict=True):
                control = prev["scores"][key]
                if q["rejected"] != bool(control["generation_rejected"]):
                    raise ValueError("Changed rejection")
                rec = {}
                for j in METHODS:
                    ops = [] if q["rejected"] else q[k][j]
                    rec[j] = evaluate(ops, sites, truth, control["complete"])
                o = rec["contour"]
                if (o["hits"][2], o["full"][2], o["matched"]) != (
                    control["correct"],
                    control["full_rule"],
                    control["matched"],
                ):
                    raise ValueError("Incorrect control grade")
                u = {} if q["rejected"] else q[k]
                flags = u.get("flags", [])
                rec.update(
                    directed=len(flags),
                    named=sum(level < 2 for _, level, _, _ in flags),
                    eligible=sum(n > 0 for _, _, n, _ in flags),
                    informative=sum(m for *_, m in flags),
                )
                for j in METHODS[1:]:
                    changed = [
                        h
                        for h, (x, y) in enumerate(
                            zip(u.get(j, []), u.get("contour", []), strict=True)
                        )
                        if x != y
                    ]
                    if not set(changed) <= {a for a, _, n, _ in flags if n}:
                        raise ValueError("Change outside support")
                    rec[j + "_changed"] = len(changed)
                rec["opportunity"] = bool(w[arm] and w[arm]["model"] and k == "model")
                if rec["opportunity"]:
                    if not control["complete"] or control["side"] != control["matched"]:
                        raise ValueError("Wrong model opportunity")
                    rec["oracle"] = oracle([u[j] for j in METHODS], sites, truth)
                result[arm][k] = rec
        return result

    out = root / "conditional_stitch_grade"
    if published:
        meta, fs = inputs(out, "all", Path(__file__).stem)
        if stamp != meta:
            raise ValueError("Changed protocol")
        rows = []
        for i in range(1, 501):
            r = checked(out, fs, i)
            if r != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **one(i, f"case_{i:03d}.json"),
            }:
                raise ValueError("Changed grade")
            rows.append(r)
    else:
        rows = archive(out, stamp, first, one, tables)

    if not first:
        t = tables(rows)
        for k, z in t.items():
            path = out / "all" / k
            if (
                render(z) != path.read_bytes()
                or published
                and (Path("reports") / k).read_bytes() != path.read_bytes()
            ):
                raise ValueError("Different aggregate")
            print(k, digest(path))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "look", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
