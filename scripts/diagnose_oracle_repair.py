"""Paired validation diagnostic on the original harvest and the frozen SGSL views."""
import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from sewable.check import check_pattern
from sewable.core import ConstraintGraph, Pattern
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve


def check_geometry(pattern, graph):
    report = check_pattern(pattern, graph).to_json()
    return {level: report["summary"][level] for level in ("T0", "T1", "T2")}


def diagnose(pattern, graph, config):
    initial = check_geometry(pattern, graph)
    result = solve(pattern.copy(), graph, config)
    final = check_geometry(result.pattern, graph)
    hard_failures = Counter(c.type for c in graph.constraints if c.id in result.unsolvable)
    return {
        "before": initial,
        "solver": result.summary(),
        "accepted": bool(accepted(result)),
        "after": final,
        "joint": bool(accepted(result)) and all(
            final[level]["status"] in ("pass", "warn") for level in ("T0", "T1", "T2")
        ),
        "unsolvable_types": hard_failures,
        "constraint_types": Counter(c.type for c in graph.constraints),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="SFT directory")
    parser.add_argument("--harvest", type=Path, required=True, help="Selected validation shards JSONL")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--explicit-mirrors", action="store_true",
                        help="Use the solver's existing linear mirror rows instead of exact elimination")
    parser.add_argument("--views", nargs="+", choices=("native", "v1_clean", "v1_pert",
                        "v2_clean", "v2_pert", "v2_sparse"),
                        default=["native", "v1_clean", "v1_pert", "v2_clean", "v2_pert"])
    args = parser.parse_args()
    views = {
        "v1_clean": "freeze_len", "v1_pert": "freeze_pert",
        "v2_clean": "freeze_v2_len", "v2_pert": "freeze_v2_pert",
        "v2_sparse": "freeze_v2_sparse",
    }
    records = {}
    for view, folder in views.items():
        if view not in args.views and view != "v1_clean":
            continue
        with (args.data / folder / "sft.val.jsonl").open() as stream:
            records[view] = list(map(json.loads, islice(stream, args.limit)))
        if len(records[view]) != args.limit:
            raise ValueError(f"Incomplete validation input for {view}")
    selected = {r["garment_id"] for r in records["v1_clean"]}
    with args.harvest.open() as stream:
        harvest = {r["id"]: r for r in map(json.loads, stream) if r["id"] in selected}
    assert set(harvest) == selected and len(selected) == args.limit
    config = SolverConfig(max_move_mm=5.0, move_budget="fail", eliminate_mirror=not args.explicit_mirrors)
    with args.out.open("x", buffering=1) as out:
        for idx, base in enumerate(records["v1_clean"]):
            gid = base["garment_id"]
            native = harvest[gid]
            for view in args.views:
                row = {"id": base["id"], "geometry": view, "eliminate_mirror": config.eliminate_mirror}
                if view == "native":
                    pattern = Pattern.from_json(native["pattern"])
                    graph = ConstraintGraph.from_json(native["constraints"])
                else:
                    rec = records[view][idx]
                    assert rec["id"] == base["id"]
                    assert rec["messages"][-1] == base["messages"][-1]
                    target = rec["messages"][-1]["content"][0]["text"]
                    pattern, graph, problems = text_to_pattern(target, geometry_text=rec["geometry_text"])
                    if schema_violations(problems):
                        row["decode_failure"] = problems
                if "decode_failure" not in row:
                    try:
                        row.update(diagnose(pattern, graph, config))
                    except (ValueError, ArithmeticError, RuntimeError) as error:
                        row["evaluation_failure"] = f"{type(error).__name__}: {error}"
                print(json.dumps(row), file=out)
            print(f"{idx + 1}/{args.limit} {gid}", flush=True)


if __name__ == "__main__":
    main()
