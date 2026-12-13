"""Independently rematch only redrawn pooled predictions before joining the original archive."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, record_json
from project_run_pool import ARMS
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact


def run(paired, refs, vec, pool, control, signed, out, first):
    roots = [vec, pool, control, signed]
    names = (
        "draw_panel_vectors",
        "project_run_pool",
        "grade_run_pool",
        "grade_signed_feed",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    links = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["refs"] != digest(refs)
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["inputs"][0] != links[0]
        or meta[2]["inputs"][-1] != links[1]
        or meta[2]["inputs"][0] != links[0]
    ):
        raise ValueError("Different drawings")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **meta[3]["helpers"],
                **signature(
                    (
                        *names,
                        "grade_port_stream",
                        "score_coupled_images",
                        "score_stitch_program",
                        "stitch_topology",
                        "run_free_boundary",
                    )
                ),
            },
            "inputs": links,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    changes = 0
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        v, u, b, g = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            u["input"][0] != hh[0]
            or b["input"][-1] != hh[1]
            or b["input"][0] != hh[0]
            or g["input"][2] != b["input"][1]
        ):
            raise ValueError("Different prediction")
        scores = {}
        proof = {}
        if u["entries"]:
            truth = reference(ref)
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            cache = {}
            for m in ARMS:
                if not u["changes"][m]:
                    continue
                e = u["entries"][u["owners"][m]]
                key = compact(e["solution"])
                if key not in cache:
                    res, t = evaluate(
                        ref,
                        target,
                        truth,
                        {
                            "drawing": v["drafts"]["free"]["drawing"],
                            "solutions": dict.fromkeys(RULES, e["solution"]),
                        },
                        g["exact"]["plain"],
                    )
                    cache[key] = m
                    scores[m] = {k: res["program"][k] for k in FIELDS}
                    proof[m] = t
                    changes += 1
                else:
                    scores[m] = scores[cache[key]]
                    proof[m] = {"owner": cache[key]}
                if any(
                    scores[m][k] != b["scores"][m + "_pool"][k]
                    for k in ("directed", "over")
                ):
                    raise ValueError("Different fixed errors")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "scores": scores,
            "proof": proof,
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, changes, flush=True)
    if len(files) != (8 if first else 500):
        raise ValueError("Missing sample")
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "vec", "pool", "control", "signed", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
