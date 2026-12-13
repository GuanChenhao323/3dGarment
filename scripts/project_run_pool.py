"""Replace spatially varying ratios without changing the predicted amount per side."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_runs import reduce_runs
from predict_stitch_program import digest, record_json
from run_free_boundary import attempt
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import decoded
from uniform_seam_runs import redistribute

from sewable.gen.stitch_program import compact

ARMS = ("margin", "separate", "coupled", "measured")


def project(v, z):
    d = v["drafts"]["free"]["drawing"]
    if d["status"] != "ok":
        return {
            "entries": {},
            "owners": {m: m for m in ARMS},
            "changes": dict.fromkeys(ARMS, 0),
        }
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    graph = decoded(p)
    if any(
        (s.a, s.b) != (u, w) for s, (u, w, _) in zip(p.stitches, graph[1], strict=True)
    ):
        raise ValueError("Noncanonical endpoints")
    blocks = reduce_runs(graph)[1]
    entries = {}
    owners = {}
    changes = {}
    cache = {}
    for m in ARMS:
        prior = z["entries"][z["owners"][m]]["ops"]
        before = {pair(*op[1:3]): op for op in prior}
        after = {}
        changes[m] = 0
        for block in blocks:
            pooled = redistribute(block, before, lambda k: p.edge(k).length())
            changes[m] += int(any(pooled[k] != before[k] for k in block))
            after.update(pooled)
        if set(after) != set(before):
            raise ValueError("Changed seam addresses")
        if not changes[m]:
            owners[m] = m
            continue
        ops = [after[k] for k in sorted(after)]
        key = compact(ops), m != "margin"
        if key not in cache:
            k = "pooled_" + m
            entries[k] = {"solution": attempt(p, ops, True, m != "margin"), "ops": ops}
            cache[key] = k
        owners[m] = cache[key]
    return {"entries": entries, "owners": owners, "changes": changes}


def run(vec, blind, out, first):
    names = ("draw_panel_vectors", "project_common_start")
    _, vh = inputs(vec, "all", names[0])
    z, zh = inputs(blind, "all", names[1])
    if not out.resolve().is_relative_to(Path.home().resolve()) or z["inputs"][
        0
    ] != digest(vec / "all/done.json"):
        raise ValueError("Wrong common start")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **z["helpers"],
                **signature(
                    (
                        *names,
                        "paired_runs",
                        "uniform_seam_runs",
                        "stitch_topology",
                        "score_stitch_program",
                    )
                ),
            },
            "inputs": [digest(p / "all/done.json") for p in (vec, blind)],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        v = checked(vec, vh, i)
        q = checked(blind, zh, i)
        if q["input"][0] != vh[f]:
            raise ValueError("Different sample")
        record_json(
            out / f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": [vh[f], zh[f]],
                        **project(v, q),
                    }
                )
            ),
        )
        rows[f] = digest(out / f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("vec", "blind", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
