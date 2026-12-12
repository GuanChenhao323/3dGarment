"""Separate direct and indirect changes on independently matched seams. No new solves."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from audit_stitch_novelty import records
from bind_gather_amounts import MODES, role
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from score_bound_amounts import restore_grade
from score_stitch_program import matched_ops
from solve_local_seam_graph import residual
from summarize_bound_amounts import ARCHIVE, collect, write

from sewable.gen.schema import text_to_pattern

KINDS = ("oriented", "reverse", "false_equal", "false_ease", "missed", "other")


def classify(t, p):
    if pair(*t[1:3]) != pair(*p[1:3]):
        raise ValueError("Different seam")
    if t[0] == "gather":
        if p[0] != "gather":
            return "missed"
        return "oriented" if role(t) == role(p) else "reverse"
    if p[0] == "gather":
        return {"seam_equal": "false_equal", "ease": "false_ease"}[t[0]]
    return "other"


def failed(trace, name):
    visited = set()
    while "same_as" in trace[name]:
        if name in visited:
            raise ValueError("Cyclic reuse")
        visited.add(name)
        name = trace[name]["same_as"]
    return set(trace[name]["bad"])


def attribute(root, audit, plans, scores, out, pilot):
    tab, ids = collect(scores, plans, pilot, None)
    raw = root / "pilot4b/geomonly/raw.jsonl"
    if digest(raw) != ARCHIVE:
        raise ValueError("Archive changed")
    table = {r["rank"]: r for r in read(plans / "plans.json")}
    totals = {(m, k): Counter() for m in MODES for k in KINDS}
    h = hashlib.sha256()
    for i, x in enumerate(records(raw), 1):
        if i not in ids or not (scores / f"trace_{i:03d}.json").exists():
            continue
        path = audit / "all" / f"case_{i:03d}.json"
        h.update(bytes.fromhex(digest(path)))
        obs = read(path)
        if obs["id"] != x["id"]:
            raise ValueError("Shifted archive")
        p = text_to_pattern(x["text"])[0]
        truth = matched_ops(restore_grade(p, obs["seams"]))
        raw_bad = {j for j, t in enumerate(truth) if residual(p, t) > 3}
        trace = read(scores / f"trace_{i:03d}.json")
        orig = failed(trace, "image")
        pred = {pair(*op[1:3]): op for op in table[i]["image"]}
        kinds = [classify(t, pred[pair(*t[1:3])]) for t in truth]
        for m in MODES:
            bad = failed(trace, m)
            a = tab[i, m]
            if (
                len(truth),
                kinds.count("oriented"),
                len(raw_bad),
                len(bad),
                len(raw_bad - bad),
                len(bad - raw_bad),
            ) != tuple(
                a[k]
                for k in ("matched", "eligible", "before", "over", "fixed", "harmed")
            ) or not bad.issubset(
                range(len(truth))
            ):
                raise ValueError("Trace disagrees with counts")
            trial = {pair(*op[1:3]): op for op in table[i][m]}
            for j, k in enumerate(kinds):
                key = pair(*truth[j][1:3])
                totals[m, k].update(
                    n=1,
                    changed=trial[key] != pred[key],
                    before=j in raw_bad,
                    over=j in bad,
                    fixed=j in raw_bad - bad,
                    harmed=j in bad - raw_bad,
                    removed=j in orig - bad,
                    added=j in bad - orig,
                )
    if h.hexdigest() != read(scores / "protocol.json")["refs"]:
        raise ValueError("Missing case or different grade")
    out.mkdir(exist_ok=False, parents=True)
    write(
        out / "summary.csv",
        [
            {
                "method": m,
                "kind": k,
                **{
                    name: v[name]
                    for name in (
                        "n",
                        "changed",
                        "before",
                        "over",
                        "fixed",
                        "harmed",
                        "removed",
                        "added",
                    )
                },
            }
            for (m, k), v in totals.items()
        ],
    )
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(scores / "cases.csv"),
            "refs": h.hexdigest(),
        },
    )
    print("Checked", len(ids), "designs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "audit", "plans", "scores", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--pilot", action="store_true")
    attribute(**vars(parser.parse_args()))
