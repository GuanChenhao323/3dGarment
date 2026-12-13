"""Compare graph diversity, coverage and blind choice before and after prefix pruning."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_prefix_addresses import capacity
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from probe_opening_bits import canonical
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import FIELDS, cohorts, score
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_opening_bits import VARIANTS

ALL = ("plain", *VARIANTS)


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
                        **{
                            k: sum(r["counts"][m][k] for r in g)
                            for k in g[0]["counts"][m]
                        },
                        **{k: sum(r[m][s][k] for r in g) for k in FIELDS},
                    }
                )
            if len(rows) != 500:
                continue
            for m in ALL:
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
                    [
                        [x[m][s][k] - x["prior_scores"][m][s][k] for k in keys]
                        for x in g
                    ],
                    float,
                )
                for k, col, ci in zip(keys, d.T, interval(d), strict=True):
                    tests.append(
                        {**effect(tag, m, "old_" + m, k, col, ci), "policy": s}
                    )
    return {"summary.csv": table, **({"pairs.csv": tests} if tests else {})}


def choice(b):
    j = b["picks"]["mean"]
    return canonical(b["beam"][j]["actions"]) if j is not None else None


def diversity(before, after, cache):
    def keys(block):
        seq = [tuple(canonical(p["actions"])) for p in block["beam"]]
        for t in seq:
            if t not in cache:
                cache[t] = contour_key(*shape(list(t)))
        return seq, {cache[t] for t in seq}

    a, x = keys(before)
    b, y = keys(after)
    if len(b) != len(set(b)):
        raise ValueError("Duplicated normalized prefix")
    return {
        "old_paths": len(a),
        "old_sequences": len(set(a)),
        "old_unique": len(x),
        "unique": len(y),
        "gained": len(y - x),
        "lost": len(x - y),
        "same": int(choice(before) == choice(after)),
        "old_repeat": int(len(set(a)) < len(a)),
    }


def run(paired, refs, pred, prior, base, out, first):
    part = "first" if first else "all"
    pm, pf = inputs(pred, part, "predict_unique_prefix")
    gm, gf = inputs(prior, "all", "score_opening_bits")
    bm, bf = inputs(base, "all", "predict_opening_bits")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["small"]
        or pm["paired"] != digest(paired / "paired.json")
        or gm["pred"] != pm["old"]
        or pm["old"] != digest(base / "protocol.json")
        or gm["refs"] != digest(refs)
        or bm["paired"] != pm["paired"]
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
                        "predict_unique_prefix",
                        "predict_opening_bits",
                        "score_opening_bits",
                        "score_live_address",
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
    graphs = {}
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        x = checked(pred, pf, i)
        old = checked(prior, gf, i)
        b = checked(base, bf, i)
        if (
            not old["input"] == x["input"] == bf[f.name]
            or x["canonical"] != b["canonical"]
        ):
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
            "population": old["population"],
            "counts": {m: diversity(b[m], x[m], graphs) for m in ALL},
            "prior_scores": {m: score(b[m], target, expected, cache) for m in ALL},
            **{m: score(x[m], target, expected, cache) for m in ALL},
        }
        if any(row["prior_scores"][m] != old[m] for m in ALL):
            raise ValueError("Old graph grade")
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
