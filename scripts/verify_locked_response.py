"""Rebuild local scores from the original stitch correspondence and raw declarations."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_edit_preservation import SCORES
from locked_edge_response import ARMS, READERS, STEP
from paired_controls import references
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from trace_paired_policy_disagreement import study

from sewable.check import check_pattern


def accepts(lengths, spec):
    kind, a, b, k = spec
    x, y = lengths[a], lengths[b]
    if kind == "gather":
        return abs(x / k - y) <= 3
    if kind == "ease":
        return y - x <= 3 and x / (1 + k) - y <= 3
    if kind != "seam_equal":
        raise ValueError("Unknown operation")
    return abs(x - y) <= 3


def verify(p, links, labels, edits, grade):
    specs = {}
    for s, h in zip(p.stitches, links, strict=True):
        if h["source"] == "unmatched":
            continue
        ga, gb = h["gt"]
        kind, d, k, _ = labels[pair(ga, gb)]
        a, b = (s.a, s.b) if d == tuple(ga) else (s.b, s.a)
        specs[pair(a, b)] = (kind, a, b, k)
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    motions = {t["index"]: t for t in edits["trials"]}
    raw = {a: p.edge(a).length() for key in keys for a in key}
    good = {key for key, v in specs.items() if accepts(raw, v)}
    stats = Counter()
    panels = set()
    tested = False
    for t in grade["trial"]:
        i = t["index"]
        k = keys[i]
        z = motions[i]
        kind, donor, _, _ = specs[k]
        hit = {
            name: int(v[0] == kind and (kind == "seam_equal" or donor == tuple(v[1])))
            for name, v in z["ops"].items()
        }
        if hit != t["hit"] or kind != t["kind"] or (k in good) != t["valid"]:
            raise ValueError("Wrong target")
        stats["seams"] += 1
        for j, e in enumerate(z["edits"]):
            a = k[j // 2]
            memo = {}
            for r in READERS:
                saved = t["edits"][j][r]
                m = e.get("results", {}).get(r, {})
                if "moves" not in m:
                    if not saved["blocked"] or saved["success"]:
                        raise ValueError("Blocked")
                    stats["blocked"] += 1
                    continue
                code = tuple((name, ix, *v) for name, ix, v in m["moves"])
                if code not in memo:
                    lengths = raw.copy()
                    original = {}
                    panels.clear()
                    for name, ix, v in m["moves"]:
                        pan = p.panels[name]
                        original[name, ix] = pan.vertices[ix].copy()
                        if np.linalg.norm(pan.vertices[ix] - v, ord=1) > 10.00001:
                            raise ValueError("Outside motion budget")
                        pan.vertices[ix] = v
                        panels.add(name)
                    for name in panels:
                        p.panels[name].sync_edges()
                    for addr in lengths:
                        if addr[0] in panels:
                            lengths[addr] = p.edge(addr).length()
                    if abs(lengths[a] - raw[a] - STEP[j % 2]) > 0.001:
                        raise ValueError("Moved pin")
                    ok = {key for key, v in specs.items() if accepts(lengths, v)}
                    if not tested and r == "model":
                        cut = check_pattern(p).to_json()["summary"]["T1"]["status"]
                        if cut == "skip" or (cut == "fail") != bool(saved["cut"]):
                            raise ValueError("Cutting discrepancy")
                        stats["cut_spotcheck"] += 1
                        tested = True
                    memo[code] = ok
                    for (name, ix), v in original.items():
                        p.panels[name].vertices[ix] = v
                    for name in panels:
                        p.panels[name].sync_edges()
                ok = memo[code]
                harm = good - ok - {k}
                if (
                    saved["target"] != int(k in ok)
                    or saved["broken"] != len(harm)
                    or saved["success"]
                    != int(k in ok and not harm and not saved["cut"])
                ):
                    raise ValueError("Different physical grade")
                stats["realized"] += 1
    return stats


def run(val, refs, draw, look, root):
    cases, texts, _ = answers(val.parent / "paired", val, False)
    cohort, _, df, lf = study(val, refs, draw, look)
    grades = root / "locked_grades"
    moves = root / "locked_responses"
    meta, gi = inputs(grades, "all", "grade_locked_edges")
    _, mi = inputs(moves, "all", "locked_edge_response")
    if not (
        cases == cohort
        and digest(grades / "all/done.json") == SCORES
        and digest(moves / "all/done.json") == meta["sources"][0]
    ):
        raise ValueError("Different archives")
    targets = references(cases, "val", refs)
    summary = {a: Counter() for a in ARMS}
    for i, c in enumerate(cases, 1):
        name = f"case_{i:03d}.json"
        old = checked(look, lf, i)
        g = checked(grades, gi, i)
        r = checked(moves, mi, i)
        if not (
            g["input"] == [mi[name], lf[name]]
            and old["input"] == df[name] == r["input"][0]
        ):
            raise ValueError("Wrong grade")
        labels = expected(*reference(targets[c["garment_id"]]))
        for arm in ARMS:
            if g[arm]["trial"]:
                p = parse_output(texts[arm][i - 1], arm)[0]
                summary[arm].update(
                    verify(p, old["proof"][arm]["initial"], labels, r[arm], g[arm])
                )
    for k, s in summary.items():
        if s["seams"] * 4 * len(READERS) != s["blocked"] + s["realized"]:
            raise ValueError("Missing interventions")
        print(k, s)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "look", "root"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
