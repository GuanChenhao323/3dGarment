"""Grade sealed address candidates independently of drawing and ratio prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_prefix_addresses import capacity
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_assignment import METRICS
from score_joint_runs import effect
from score_prefix_beam import compare
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import interval
from train_live_address import VARIANTS

ALL = ("plain", *VARIANTS)
FIELDS = (*METRICS, "panels", "stitches", "both")


def score(block, target, expected, cache):
    beam = block["beam"]
    if len(beam) > 8 or choices(beam) != block["picks"]:
        raise ValueError("Bad ranking")
    rows = []
    for p in beam:
        a = p["actions"]
        if tuple(a) not in cache:
            graph = shape(a)
            v = compare(graph, target)
            degrees, rings = capacity(graph)
            v.update(
                degrees=int(degrees == expected[0]), rings=int(rings == expected[1])
            )
            cache[tuple(a)] = {k: v[k] for k in FIELDS}
        rows.append(cache[tuple(a)])
    j = block["picks"]["mean"]
    return {
        "mean": rows[j] if rows else dict.fromkeys(FIELDS, 0),
        "any": {k: max((r[k] for r in rows), default=0) for k in FIELDS},
        "paths": len(rows),
        "individual": rows,
    }


def cohorts(rows):
    yield from groups(rows)
    for tag, keep in (
        ("new_order", lambda r: r["novel"]),
        ("other", lambda r: r["population"] == "other"),
        ("unseen_other", lambda r: r["population"] == "other" and r["unseen"]),
    ):
        g = [x for x in rows if keep(x)]
        if g:
            yield tag, g


def report(rows):
    table, tests = [], []
    for tag, g in cohorts(rows):
        for s in ("mean", "any"):
            for m in ALL:
                table.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "policy": s,
                        "method": m,
                        "paths": sum(r[m]["paths"] for r in g),
                        "same": sum(r["same"][m] for r in g),
                        **{k: sum(r[m][s][k] for r in g) for k in FIELDS},
                    }
                )
            if len(rows) != 500:
                continue
            for m in VARIANTS:
                keys = (
                    "valid",
                    "stitches",
                    "both",
                    "degrees",
                    "incidence",
                    "oriented",
                    "exact",
                )
                d = np.array(
                    [[x[m][s][k] - x["plain"][s][k] for k in keys] for x in g], float
                )
                for k, col, ci in zip(keys, d.T, interval(d), strict=True):
                    tests.append({**effect(tag, m, "plain", k, col, ci), "policy": s})
    return {"summary.csv": table, **({"pairs.csv": tests} if tests else {})}


def choice(b):
    j = b["picks"]["mean"]
    return b["beam"][j]["actions"] if j is not None else None


def run(paired, refs, pred, prior, base, out, first):
    part = "first" if first else "all"
    pm, pf = inputs(pred, part, "predict_live_address")
    gm, gf = inputs(prior, "all", "score_part_aux")
    bm, bf = inputs(base, "all", "grade_panel_vectors")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["small"]
        or pm["paired"] != digest(paired / "paired.json")
        or gm["pred"] != pm["old"]
        or not gm["refs"] == bm["refs"] == digest(refs)
    ):
        raise ValueError("Wrong reference")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **gm["helpers"],
                **signature(
                    (
                        "predict_live_address",
                        "score_part_aux",
                        "grade_panel_vectors",
                        "anonymous_pattern",
                        "score_anonymous_beam",
                        "score_prefix_beam",
                    )
                ),
            },
            "refs": digest(refs),
            "pred": digest(pred / "protocol.json"),
            "prior": digest(prior / "all/done.json"),
            "base": digest(base / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    n = 8 if first else 500
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        x = checked(pred, pf, i)
        old = checked(prior, gf, i)
        b = checked(base, bf, i)
        if old["input"] != x["input"] or old["unseen"] != b["unseen"]:
            raise ValueError("Changed baseline")
        obj = json.loads(ref["geometry_text"])
        target = structure(obj)
        expected = capacity(target)
        cache = {}
        row = {
            "rank": i,
            "source": stamp,
            "input": pf[f.name],
            "prior": gf[f.name],
            "base": bf[f.name],
            "unseen": old["unseen"],
            "novel": old["novel"],
            "population": b["population"],
            "same": {m: int(choice(x[m]) == choice(x["plain"])) for m in ALL},
            **{m: score(x[m], target, expected, cache) for m in ALL},
        }
        for policy in ("mean", "any"):
            if any(
                row["plain"][policy][k] != v for k, v in old["plain"][policy].items()
            ):
                raise ValueError("Failed control replay")
        record_json(f, row)
        rows.append(row)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    if len(rows) != n:
        raise ValueError("Missing cases")
    finish(out, part, files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "prior", "base", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
