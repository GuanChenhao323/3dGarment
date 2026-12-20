"""Enumerate complete directed correspondences before bounding scalar calibration."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from audit_ordered_instructions import annotated, quality, rings
from compare_vertex_transfer import inputs
from diagnose_cycle_arcs import PREV, maps, prepare
from draw_port_stream import checked
from fit_contour_amounts import load_fit
from grade_cycle_options import PRED, nearest
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_cycle_options import FIT, READERS
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import structure

PLAN = Path("docs/monotone-gathers.md")


def combine(n, choices):
    # Components can have interchangeable copies. Collapse identical sets of directed links.
    counts = [set() for _ in range(n)]
    for i, j, links in choices:
        counts[i].add((j, tuple(sorted(links))))
    order = sorted(range(n), key=lambda i: len(counts[i]))

    @lru_cache(None)
    def finish(k, used):
        if k == n:
            return {()}
        out = set()
        for j, links in counts[order[k]]:
            if used & (1 << j):
                continue
            for other in finish(k + 1, used | (1 << j)):
                out.add(tuple(sorted(links + other)))
        return out

    return sorted(finish(0, 0))


def options(g, seq, p, bank, gt, truth, old):
    pred, arcs = prepare(g, seq, p, bank)
    goal = rings(truth, True)
    if len(pred) != len(goal):
        raise ValueError("Mismatched components")
    variants = combine(len(pred), maps(pred, goal))
    if not variants:
        raise ValueError("Expected at least one witness")
    records = []
    for pairs in variants:
        if (
            len(pairs) != len(arcs)
            or {u for u, v in pairs} != set(arcs)
            or len({v for u, v in pairs}) != len(arcs)
        ):
            raise ValueError("Nonbijective directed assignment")
        requests = []
        for u, v in pairs:
            kind, pool, d, r, amount = arcs[u]
            mate, _, mark = truth[1][v]
            if mark[0] != kind or not mark[1] or gt.edge(mate).length() != mark[3]:
                raise ValueError("Bad donor")

            def hit(t, kind=kind, mark=mark):
                return int(quality((kind, True, t, None), mark) == 4)

            requests.append(
                {
                    "u": u,
                    "v": v,
                    "kind": kind,
                    "d": d,
                    "r": r,
                    "x": gt.edge(v).length(),
                    "y": mark[3],
                    "t": mark[2],
                    "amount": amount,
                    "original": hit(amount),
                    "pool": hit(nearest(pool.values, mark[2])),
                }
            )
        records.append(requests)
    for k, j in (("original", 7), ("pool", 5)):
        if any(all(x[k] for x in a) for a in records) != (old >= j):
            raise ValueError("Coverage changed")
    return records


def run(val, adr, refs, amounts, root, first):
    hashes, _, _, _, texts, truth = load_sources(val, adr, refs)
    src = root / "cycle_options"
    prev = root / "option_scores"
    out = root / "gather_witnesses"
    _, pf = inputs(src, "all", "predict_cycle_options")
    history, of = inputs(prev, "all", "grade_cycle_options")
    if (
        digest(src / "all/done.json") != PRED
        or digest(prev / "all/done.json") != PREV
        or digest(refs) != history["refs"]
        or digest(amounts / "fit/all/done.json") != FIT
    ):
        raise ValueError("Wrong sources")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "pred": PRED,
        "prev": PREV,
        "refs": digest(refs),
        "bank": FIT,
        "drawings": hashes,
        "helpers": {
            **history["helpers"],
            **signature(
                (
                    "predict_cycle_options",
                    "grade_cycle_options",
                    "diagnose_cycle_arcs",
                    "fit_contour_amounts",
                )
            ),
        },
    }
    bank = load_fit(amounts)

    def one(i, name):
        p = checked(src, pf, i)
        old = checked(prev, of, i)
        if old["input"][0] != pf[name] or p["design"] != truth[i - 1]["design_id"]:
            raise ValueError("Wrong order")
        result = {}
        if max(old[k] for k in READERS) >= 3:
            text = texts["geometry"][i - 1]
            g = json.loads(text)
            pattern = parse_output(text, "geometry")[0]
            gt, graph = reference(truth[i - 1])
            labels = annotated(
                structure(json.loads(truth[i - 1]["geometry_text"])),
                truth=expected(gt, graph),
            )
            for m in READERS:
                if old[m] >= 3:
                    result[m] = options(
                        g, p["options"][m], pattern, bank, gt, labels, old[m]
                    )
        return {
            "input": [pf[name], of[name]],
            "nonmodal": old["nonmodal"],
            "old": {k: old[k] for k in READERS},
            "maps": result,
        }

    rows = archive(out, stamp, first, one)
    for k in READERS:
        counts = [len(r["maps"].get(k, [])) for r in rows]
        print(k, sum(v > 0 for v in counts), sum(counts), max(counts))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "amounts", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
