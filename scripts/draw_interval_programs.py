"""Project sealed interval requests on original Free drafts, without reference access."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_port_stream import checked
from plan_conditional_links import private
from predict_receiver import solve
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from seam_fragments import signature

from sewable.gen.stitch_program import compact

READERS = ("joint", "matched", "role", "median")
SPEC = Path("docs/interval-drawings.md")
SEALED = "2f823afd651fb221878e66f68291b46aec6b2878fa527d5c0725227ccd9581cb"


def project(old, blind):
    cache = {(e["draft"], compact(e["rules"])): i for i, e in enumerate(old["entries"])}
    fresh = []
    runs = {}
    for s in ALL:
        base = old["entries"][old["runs"][s]["original"]]
        u = base["draft"]
        d = old["drawings"][u]
        codes = blind["runs"]["typed_" + s]
        if (
            base["rules"] != codes["original"]
            or old["entries"][old["runs"][s]["mode"]]["rules"] != codes["mode"]
        ):
            raise ValueError("Wrong addresses")
        runs[s] = {}
        for k in READERS:
            rules = codes[k]
            key = u, compact(rules)
            if key not in cache:
                sol = (
                    solve(d, {"independent": rules})["independent"]
                    if d["status"] == "ok"
                    else {"status": "generation_rejected"}
                )
                cache[key] = len(old["entries"]) + len(fresh)
                fresh.append({"draft": u, "rules": rules, "solution": sol})
            runs[s][k] = cache[key]
    return {"runs": runs, "fresh": fresh}


def run(root, first, replay):
    private(root)
    prior = root / "forest_patterns"
    blind = root / "interval_predictions"
    m, f = inputs(prior, "all", "draw_forest_programs")
    n, g = inputs(blind, "all", "predict_interval_neighbors")
    shared = ("typed_draw", "typed_repeat_draw")
    if (
        digest(blind / "all/done.json") != SEALED
        or any(m["origin"][k] != n["origin"][k] for k in shared)
        or m["paired"] != n["paired"]
    ):
        raise ValueError("Different training cohort")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": n["paired"],
        "predictions": SEALED,
        "drafts": digest(prior / "all/done.json"),
        "helpers": signature(
            (
                "draw_forest_programs",
                "predict_interval_neighbors",
                "free_pair_readout",
                "predict_receiver",
                "run_free_boundary",
                "direct_gather_mode",
                "repeat_typed_grade",
            )
        ),
    }

    def one(i):
        name = f"case_{i:03d}.json"
        a = checked(prior, f, i)
        b = checked(blind, g, i)
        if any(a["input"][k] != b["input"][k] for k in shared):
            raise ValueError("Different designs")
        return {"input": [f[name], g[name]], **project(a, b)}

    batch(root / "interval_drawings", meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
