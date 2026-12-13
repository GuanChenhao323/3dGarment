"""Score complete instructions at frozen addresses, including generation failures."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from read_seam_neighborhoods import KEYS, PARTITIONS, SOURCES, graph_id
from score_coupled_images import cohort
from score_rule_recovery import SCRIPT_NAMES, expected, materialize, score
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import expand

ROOTS = (*SCRIPT_NAMES, "add_ease_instructions", "read_seam_neighborhoods")


def measure(res):
    a = res["all"]
    z = {
        "target": a["target"],
        "matched": a["match"],
        "complete": a["complete"],
        "full_side": a["full_side"],
        "full": a["full_rule"],
        "correct": a["three"],
    }
    for kind, key in (
        ("seam_equal", "plain"),
        ("ease", "ease"),
        ("gather", "gather"),
        ("other_gather", "other"),
    ):
        z[key + "_target"] = res[kind]["target"]
        z[key + "_correct"] = res[kind]["three"]
        z[key + "_pred"] = res[kind]["pred"]
    return z


def one(ref, seq):
    truth = expected(*reference(ref))
    m = seq[-1]
    valid = seq[4]["scores"]["separate"]["valid"]
    if bool(m["result"]) != bool(valid):
        raise ValueError("Different rejection")
    if valid:
        entries, traces = materialize(*seq[:7])
        obj = entries["separate"]["drawing"]["geometry"]
        if m["stitches"] != obj["stitches"] or m["group"] != graph_id(*structure(obj)):
            raise ValueError("Different generated topology")
        trace = traces["separate"]["correspondence"]
    else:
        empty = measure(score(truth, [], [], []))
    result = {}
    for part in PARTITIONS:
        result[part] = {}
        for key in KEYS:
            result[part][key] = {}
            for source in SOURCES:
                if valid:
                    data = m["result"][part][key]
                    ops = expand(obj, data["rules"][source])
                    if sum(data["counts"].values()) != len(ops):
                        raise ValueError("Missing key")
                    value = measure(score(truth, obj["stitches"], ops, trace))
                else:
                    value = empty
                if value["complete"] != seq[4]["scores"]["separate"]["complete"]:
                    raise ValueError("Different match coverage")
                result[part][key][source] = {
                    **value,
                    **{
                        k: (data["counts"].get(k, 0) if valid else 0)
                        for k in ("observed", "tie", "missing", "backoff")
                    },
                }
    return result


def report(rows):
    totals = []
    changes = []
    for tag, seq in (
        ("total", rows),
        ("unseen", [r for r in rows if r["unseen"]]),
        ("new_output", [r for r in rows if r["omitted"] == 0]),
        ("seen_output", [r for r in rows if r["omitted"] > 0]),
    ):
        if not seq:
            continue
        cache = {}
        for part in PARTITIONS:
            for key in KEYS:
                for src in SOURCES:
                    data = [r["scores"][part][key][src] for r in seq]
                    cache[part, key, src] = data
                    totals.append(
                        {
                            "support": tag,
                            "n": len(seq),
                            "partition": part,
                            "reader": key,
                            "labels": src,
                            **{k: sum(v[k] for v in data) for k in data[0]},
                        }
                    )
        comparisons = [
            (("excluded", "neighbor", "program"), other)
            for other in (
                ("excluded", "ordered", "program"),
                ("excluded", "symmetric", "program"),
                ("excluded", "neighbor", "geometry"),
                ("excluded", "neighbor", "measured4"),
                ("full", "neighbor", "program"),
            )
        ]
        for a, b in comparisons:
            metrics = (
                "full",
                "correct",
                "plain_correct",
                "ease_correct",
                "gather_correct",
            )
            delta = np.array(
                [
                    [x[k] - y[k] for k in metrics]
                    for x, y in zip(cache[a], cache[b], strict=True)
                ]
            )
            for k, v, bounds in zip(metrics, delta.T, interval(delta), strict=True):
                changes.append(
                    {
                        "support": tag,
                        "n": len(seq),
                        "base_partition": b[0],
                        "base_reader": b[1],
                        "base_labels": b[2],
                        "metric": k,
                        "delta": int(v.sum()),
                        "gained": int((v > 0).sum()),
                        "lost": int((v < 0).sum()),
                        "low_micro": bounds[1],
                        "high_micro": bounds[2],
                    }
                )
    return {"instructions.csv": totals, "changes.csv": changes}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(r, "all", k) for r, k in zip(roots, ROOTS, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[4]["refs"] != digest(refs)
        or meta[-1]["paired"] != digest(paired / "paired.json")
        or meta[-1]["training"] != meta[-2]["training"]
        or meta[-1]["source"] != [meta[-2]["inputs"][k] for k in (0, 4)]
    ):
        raise ValueError("Cohort mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[4]["helpers"],
                **signature((*ROOTS, "score_rule_recovery", "summarize_visual_mates")),
            },
            "inputs": [digest(r / "all/done.json") for r in roots],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "score_seam_neighborhoods")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        data = [checked(r, h, i) for r, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if data[-1]["input"] != [data[-2]["input"][k] for k in (0, 4)] or data[-2][
            "input"
        ][1:4] != [hh[j] for j in (1, 6, 3)]:
            raise ValueError("Archive mismatch")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "unseen": data[4]["unseen"],
            "omitted": data[-1].get("omitted", -1),
            "scores": one(ref, data),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
