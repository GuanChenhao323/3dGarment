"""Compare sealed splices and intact retrieval on the same image cohort."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from anonymous_pattern import END, NEXT
from diagnose_slots import pair_graph, truth
from fragment_pool import NORMALIZE
from layout_control import read_plan
from predict_stitch_program import digest, read, record_json
from score_slots import inputs
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

MODES = ("whole", "mixed")


def checked(baseline, pred):
    cfg = read(pred / "protocol.json")
    metadata = read(pred / "prediction.json")
    done = read(pred / "done.json")
    old = read(baseline / "protocol.json")
    if (
        cfg["fit"] != old["source"]
        or cfg["code"] != digest(Path(__file__).with_name("predict_fragments.py"))
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in cfg["helpers"].items()
        )
        or metadata["source"] != digest(pred / "protocol.json")
        or done["source"] != digest(pred / "prediction.json")
        or set(done["files"])
        != {f"case_{i:03d}.json" for i in range(1, 33 if old["pilot"] else 501)}
        or any(digest(pred / k) != v for k, v in done["files"].items())
    ):
        raise ValueError("Unsealed proposals")


@lru_cache(maxsize=8192)
def graph(t):
    sizes, pairs = read_plan(t)
    return pair_graph(sizes, pairs)


def sizes(t):
    return [len(x) for x in t[:-1].split(bytes([NEXT]))]


def grade(obj, g, keys, i):
    target, pairs = truth(g)
    known = pair_graph(target, pairs)
    unseen = int(known not in keys)
    paths = list(map(bytes, obj["paths"]))
    if (
        not len(paths)
        == len(obj["sources"])
        == len(obj["sums"])
        == len({p.translate(NORMALIZE) for p in paths})
        or obj["rank"] != i
        or any(t[-1] != END for t in paths)
    ):
        raise ValueError("Broken deduplication")
    row = {"rank": i, "unseen": unseen}
    for mode in MODES:
        r = obj[mode]
        ids = r["ids"]
        if (
            len(ids) != len(set(ids))
            or not 1 <= len(ids) <= 64
            or min(ids) < 0
            or max(ids) >= len(paths)
        ):
            raise ValueError("Invalid budget")
        best = max(ids, key=lambda a: obj["sums"][a] / len(paths[a]))
        total = max(ids, key=lambda a: obj["sums"][a])
        if (
            best != r["mean"]
            or total != r["sum"]
            or r["draw"]["rank"] != i
            or r["rules"]["rank"] != i
            or r["rules"]["status"] != r["draw"]["status"]
            or contour_key(*structure(r["draw"]["geometry"])) != graph(paths[best])
        ):
            raise ValueError("Changed decision or geometry graph")
        transformed = [j for j in ids if len(obj["sources"][j]) == 5]
        if mode == "whole" and transformed:
            raise ValueError("Invalid control")
        if any(graph(paths[j]) not in keys for j in ids if j not in transformed):
            raise ValueError("Unknown donor")
        valid = r["draw"]["status"] == "ok"
        match = [
            j
            for j in ids
            if sorted(sizes(paths[j])) == sorted(target) and graph(paths[j]) == known
        ]
        row[mode] = {
            "valid": int(valid),
            "offered": len(ids),
            "splices": len(transformed),
            "picked": int(best in transformed),
            "novel": int(graph(paths[best]) not in keys),
            "ordered": int(sizes(paths[best]) == target),
            "exact": int(valid and best in match),
            "sum_graph": int(total in match),
            "any_graph": int(bool(match)),
            "any_ordered": int(any(sizes(paths[j]) == target for j in ids)),
        }
    return row


def summarize(rows):
    table = []
    for support in ("total", "seen", "unseen"):
        group = [
            r
            for r in rows
            if support == "total" or r["unseen"] == int(support == "unseen")
        ]
        if not group:
            continue
        for mode in MODES:
            sums = {k: sum(r[mode][k] for r in group) for k in group[0][mode]}
            for k in ("exact", "any_graph"):
                delta = [r[mode][k] - r["whole"][k] for r in group]
                sums[k + "_gains"] = delta.count(1)
                sums[k + "_losses"] = delta.count(-1)
            table.append(dict(support=support, mode=mode, n=len(group), **sums))
    return table


def run(paired, refs, baseline, pred, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    checked(baseline, pred)
    cases, keys, unseen = inputs(paired, refs, baseline)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "baseline": digest(baseline / "done.json"),
            "pred": digest(pred / "done.json"),
            "refs": digest(refs),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "score_slots",
                    "diagnose_slots",
                    "stitch_topology",
                    "score_anonymous",
                )
            },
        },
    )
    rows = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        name = f"case_{i:03d}.json"
        row = grade(read(pred / name), json.loads(c["geometry_text"]), keys, i)
        if row["unseen"] != unseen[i - 1]:
            raise ValueError("Support mismatch")
        record_json(out / name, row)
        rows.append(row)
    summary = summarize(rows)
    write(out / ("first.csv" if first else "summary.csv"), summary)
    print("complete", len(rows), len(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "baseline", "pred", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
