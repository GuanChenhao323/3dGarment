"""Recover numerical instruction sets on the original development correspondence."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from check_role_gains import LOCK as CROSS
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from estimate_amount_margin import PLAN
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from project_stitch_addresses import ARMS, answers
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from trace_paired_policy_disagreement import study
from train_masked_seams import feature_bank

LOCK = "a6f4e181f35b7daebff81d251820f24b00ef35e3e0aa9b1bbd8cc8a01a39fb8b"
READERS = ("lookup", "model")


def evaluate(ops, sites, truth, complete):
    left = sites.copy()
    errors = []
    for op in ops:
        a, link = left.pop(pair(*op[1:3]))
        if link["source"] == "unmatched":
            continue
        u, v = link["gt"]
        kind, donor, t, r = truth[pair(u, v)]
        if op[0] != kind or (
            kind != "seam_equal" and (tuple(a) == tuple(op[1])) != (tuple(u) == donor)
        ):
            errors.append(None)
        else:
            errors.append(
                0.0 if t is None else abs(op[3] - t) * r / (t + int(kind == "ease"))
            )
    if left:
        raise ValueError("Missing operation")
    counts = [sum(e is not None and e <= mm for e in errors) for mm in (1, 2, 3)]
    return {
        "hits": counts,
        "full": [int(bool(complete) and h == len(truth)) for h in counts],
        "matched": len(errors),
    }


def tables(rows):
    summary = []
    for arm in ARMS:
        for k in READERS:
            g = [r[arm][k] for r in rows]
            for i in range(3):
                for f in ("full", "hits"):
                    a = [q["contour"][f][i] for q in g]
                    b = [q["margin"][f][i] for q in g]
                    delta = [x - y for x, y in zip(b, a, strict=True)]
                    summary.append(
                        {
                            "drawing": arm,
                            "reader": k,
                            "metric": f,
                            "mm": i + 1,
                            "n": len(rows),
                            "matched": sum(q["contour"]["matched"] for q in g),
                            "changed": sum(q["changed"] for q in g),
                            "contour": sum(a),
                            "margin": sum(b),
                            "higher_designs": sum(x > 0 for x in delta),
                            "lower_designs": sum(x < 0 for x in delta),
                        }
                    )
    return {"amount_margin.csv": summary}


def run(val, refs, draw, look, root, first, published):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    cohort, prior, df, lf = study(val, refs, draw, look)
    src = root / "amount_margin_draw"
    cross = root / "continued_cross"
    m, idx = inputs(src, "all", "estimate_amount_margin")
    c, cs = inputs(cross, "all", "grade_continued_roles")
    if not (
        seal == DEVELOPMENT
        and cases == cohort
        and texts["program"] == prior
        and m["plan"] == digest(PLAN)
        and digest(src / "all/done.json") == LOCK
        and digest(cross / "all/done.json") == CROSS
    ):
        raise ValueError("Changed input")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [LOCK, CROSS],
        "refs": digest(refs),
        "helpers": {
            **m["helpers"],
            **c["helpers"],
            **signature(
                (
                    "estimate_amount_margin",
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
        if not pred["input"][0] == base["input"] == df[name]:
            raise ValueError("Unpaired input")
        truth = expected(*reference(targets[cases[i - 1]["garment_id"]]))
        result = {"input": [f[name] for f in (idx, lf, cs)]}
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
                for j in ("contour", "margin"):
                    ops = [] if q["rejected"] else q[k][j]
                    rec[j] = evaluate(ops, sites, truth, control["complete"])
                o = rec["contour"]
                if (o["hits"][2], o["full"][2], o["matched"]) != (
                    control["correct"],
                    control["full_rule"],
                    control["matched"],
                ):
                    raise ValueError("Incorrect control grade")
                rec["changed"] = int(
                    not q["rejected"] and q[k]["margin"] != q[k]["contour"]
                )
                result[arm][k] = rec
        return result

    out = root / "amount_margin_grade"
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
