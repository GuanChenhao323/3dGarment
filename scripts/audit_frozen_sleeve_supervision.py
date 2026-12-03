"""Compare the held-out teacher's actual and reconstructed cap commands with source intent."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from edit_matched_cap_intents import read
from grade_frozen_sleeve_profiles import decode
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.constraints import ConstraintGraph
from sewable.core.pattern import Pattern
from sewable.gen.data import filter_graph, target_type_set
from sewable.gen.schema import constraints_text, geometry_text


def held_out(folder, wanted):
    saved = {}
    for split in ("val", "test"):
        with (folder / f"sft.{split}.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                k = r["garment_id"]
                if k in wanted and r["task"] == "geo2con":
                    if k in saved:
                        raise ValueError("Repeated held-out teacher record")
                    saved[k] = (
                        split,
                        r["geometry_text"],
                        r["messages"][-1]["content"][0]["text"],
                    )
    return saved


def run(a):
    proto = read(a.study / "protocol.json")
    if proto["source"] != digest(a.window / "registration.json") or proto[
        "records"
    ] != digest(a.study / "queries.jsonl"):
        raise ValueError("Frozen source or queries changed")
    with (a.study / "queries.jsonl").open() as f:
        queries = {q["id"]: q["geometry_text"] for q in map(json.loads, f)}
    design = {(n, h): c for n, h, c, _ in roster(SimpleNamespace(study=a.window))}
    stats = read(a.frozen / "sft.stats.json")
    cfg = stats["cfg"]
    if (
        cfg["target_completeness"] != "carry_declared"
        or not cfg["stitch_lengths_in_input"]
    ):
        raise ValueError("Different target or geometry protocol")
    types = target_type_set(cfg)
    if list(types) != stats["target_types"]:
        raise ValueError("Different target operators")
    direct = held_out(a.frozen, {c["gid"] for c in design.values()})
    a.out.mkdir(parents=True, exist_ok=True)
    stamps = {}
    result = []
    kw = {k: cfg[k] for k in ("include_roles", "include_placement")}
    for k, r in proto["cases"].items():
        if r["condition"] != "intact":
            continue
        n, h = r["rank"], r["history"]
        c = design[n, h]
        gid = c["gid"]
        root = a.harvest / ("harvest_b" + gid.split("__")[0].split("_")[-1])
        files = [root / (gid + ext) for ext in (".pattern.json", ".constraints.json")]
        stamps[k] = [digest(p) for p in files]
        pat = Pattern.load(files[0])
        graph = filter_graph(
            ConstraintGraph.load(files[1]),
            types,
            drop_uncertain=False,
            include_program_mismatch_unexplained=True,
        )
        source = geometry_text(pat, graph, stitch_lengths=True, **kw)
        target = constraints_text(pat, graph, **kw)
        same = json.loads(source) == json.loads(queries[k])
        # Some builds annotate panel or stitch metadata using the graph.
        # Only use cap references if the actual panel and seam arrays agree.
        gs, gr = json.loads(source), json.loads(queries[k])
        matched = all(gs[x] == gr[x] for x in ("panels", "stitches"))
        split = None
        direct_geometry = direct_target = None
        if gid in direct:
            split, geo, text = direct[gid]
            direct_geometry = int(json.loads(geo) == gs)
            direct_target = int(json.loads(text) == json.loads(target))
        roles = r["roles"]
        names, span = (
            decode(target, roles, [roles[t]["torso_mm"] for t in ("f", "b")], 1.2)
            if matched
            else (["unmatched"] * 2, None)
        )
        result.append(
            {
                "rank": n,
                "history": h,
                "source_factor": c["truth"],
                "heldout_split": split,
                "original_record_geometry_agrees": direct_geometry,
                "original_record_target_agrees": direct_target,
                "geometry_agrees": int(same),
                "panel_and_stitch_agreement": int(matched),
                "front_op": names[0],
                "back_op": names[1],
                "lower": span[0] if span else None,
                "upper": span[1] if span else None,
            }
        )
    if len(result) != 82:
        raise ValueError("Incomplete cohort")
    record_json(
        a.out / "protocol.json",
        {
            "registration": proto["source"],
            "queries": proto["records"],
            "stats": digest(a.frozen / "sft.stats.json"),
            "held_out": {
                s: digest(a.frozen / f"sft.{s}.jsonl") for s in ("val", "test")
            },
            "source_files": stamps,
            "script": digest(Path(__file__)),
        },
    )
    save(a.out / "scores.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("window", "study", "harvest", "frozen", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
