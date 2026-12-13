"""Evaluate subdivision agreement after the original graph and selection tests."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_runs import descriptors, mixing, reduce_runs
from predict_panel_paths import sources
from predict_panel_quota import MODES, lists
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import decoded, structure


def semantics(graph, ref):
    p, g = reference(ref)
    if decoded(p) != graph:
        raise ValueError("Changed reference")
    rules = {}
    for c in g.constraints:
        if c.type not in ("gather", "ease", "seam_equal"):
            continue
        a, b = tuple(c.args["a"]), tuple(c.args["b"])
        key = tuple(sorted((a, b)))
        if key in rules:
            raise ValueError("Multiple declarations")
        rules[key] = (
            (c.type,)
            if c.type == "seam_equal"
            else (c.type, int(a > b), c.args["r" if c.type == "gather" else "r_max"])
        )
    groups = reduce_runs(graph)[1]
    keys = {e for block in groups for e in block}
    occupied = {edge for key in keys for edge in key}
    extra = set(rules) - keys
    z = mixing(groups, {k: r for k, r in rules.items() if k in keys})
    z.update(
        outside=len(extra),
        outside_equal=sum(rules[k][0] == "seam_equal" for k in extra),
        outside_occupied=sum(bool(occupied.intersection(k)) for k in extra),
        has_outside=int(bool(extra)),
    )
    return {
        **z,
        "has_block": int(z["blocks"] > 0),
        "has_mixed": int(z["mixed_rule"] > 0),
    }


def compare(ref, raw, original, rank, grade):
    graph = structure(json.loads(ref["geometry_text"]))
    target = descriptors(graph)
    stats = semantics(graph, ref)
    before = original["paths"]["local"]
    more = rank["extra"]
    paths = [a for _, a in raw] + [r["actions"] for r in before + more]
    pools = lists(len(raw), len(before), rank["keep"], len(more))
    hits = []
    for a in paths:
        z = descriptors(shape(a))
        match = {k: int(v == target[k]) for k, v in z.items()}
        if (
            not match["exact"] <= min(match["free"], match["paired"])
            or max(match["free"], match["paired"]) > match["joint"]
        ):
            raise ValueError("Non-nested descriptors")
        hits.append(match)
    out = {}
    for m in MODES:
        j = rank["picks"][m]
        arm = m.split("_")[1]
        indices = pools[arm]
        any_hit = {"any_" + k: max(hits[i][k] for i in indices) for k in target}
        v = grade["scores"][m]
        if (
            j not in indices
            or paths[j] != rank["actions"][m]
            or any_hit["any_exact"] != v["any_exact"]
            or hits[j]["exact"] != v["exact"]
        ):
            raise ValueError("Different graph result")
        out[m] = {
            **hits[j],
            **any_hit,
            **stats,
            "gain": hits[j]["joint"] - hits[j]["free"],
            "gain_complete": (hits[j]["joint"] - hits[j]["free"]) * v["complete"],
            "gain_verified": (hits[j]["joint"] - hits[j]["free"]) * v["verified"],
            "list_gain": any_hit["any_joint"] - any_hit["any_free"],
            "rescued_counts": v["rescued_both"],
            "rescued_joint": v["rescued_both"] * any_hit["any_joint"],
        }
    return out


def run(paired, refs, guide, votes, draw, local, rank, grade, out, first):
    roots = [guide, votes, draw, local, rank, grade]
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "predict_panel_interfaces",
        "predict_panel_quota",
        "grade_panel_quota",
    )
    meta, h = zip(
        *(inputs(p, "all", name) for p, name in zip(roots, names, strict=True)),
        strict=True,
    )
    links = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[5]["refs"] != digest(refs)
        or meta[4]["paired"] != digest(paired / "paired.json")
        or [meta[5]["inputs"][j] for j in (0, 1, 2, 3, 5)] != links[:5]
    ):
        raise ValueError("Wrong archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[5]["helpers"],
                **signature(
                    (*names, "paired_runs", "score_coupled_images", "stitch_topology")
                ),
            },
            "inputs": links,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        g, v, d, l, r, z = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        hashes = [hh[f] for hh in h]
        if [z["input"][j] for j in (0, 1, 2, 3, 5)] != hashes[:5]:
            raise ValueError("Wrong case")
        values = compare(ref, sources(g, v, d), l, r, z)
        row = {
            "rank": i,
            "source": stamp,
            "input": hashes,
            "values": values,
            **{k: z[k] for k in ("unseen", "novel", "population")},
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing cases")
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m, fields in rows[0]["values"].items():
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{k: sum(r["values"][m][k] for r in group) for k in fields},
                }
            )
    finish(out, "first" if first else "all", files, {"runs.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "guide",
        "votes",
        "draw",
        "local",
        "rank",
        "grade",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
