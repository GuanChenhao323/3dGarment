"""Check saved and minimum-radius geometry on missed feasible Context commands."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_anonymous_amounts import BLIND, SLOTS
from free_boundary_lengths import failures, optimize, restore
from grade_joint_commands import ALL
from plan_conditional_links import private
from score_coupled_images import displacement
from score_stitch_program import parse_output
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def guard(p, q, ops):
    return {
        "cut": int(bool(failures(q))),
        "new_cut": int(bool(failures(q) - failures(p))),
        "degenerate": int(bool(_degenerate_edges(q, SolverConfig().min_edge_mm, p))),
        "over": sum(int(residual(q, op) > 3) for op in ops),
        "over_eps": sum(int(residual(q, op) > 3.00001) for op in ops),
        "outside": int(displacement(p, q) > 10.00001),
    }


def run(root):
    private(root)
    folder = root / "role_num_report"
    _, idx = inputs(folder, "all", "report_anonymous_execution")
    seen = set()
    distinct = set()
    counts = Counter()
    n = 0
    slot = next(k for k, v in SLOTS.items() if v == "context")
    for i in range(1, 501):
        r = checked(folder, idx, i)

        def fetch(name, j, i=i, r=r):
            return checked(root / name, {f"case_{i:03d}.json": r["input"][j]}, i)

        for s in ALL:
            z = r["scores"][s]["context"]
            if not z["full_rule"] or z["self_pass"]:
                continue
            d = fetch(BLIND[0][0], 0)
            v = fetch("role_num_solutions", 5)
            entry = (d["entries"] + v["fresh"])[v["runs"][s][slot]]
            obj = d["drawings"][entry["draft"]]["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            ops = expand(obj, entry["rules"])
            w = optimize(p, ops, turn=True, hard=True)
            if not w or w["radius"] > 10.00001:
                continue
            n += 1
            seen.add(i)
            distinct.add((i, entry["draft"], compact(entry["rules"])))
            step = entry["solution"]["step"]
            saved = restore(p, **step)
            if not any(residual(saved, op) > 3 for op in ops):
                raise ValueError("Wrong selection")
            counts["reduced_step"] += int(step["factor"] < 1)
            for arm, q in (
                ("saved", saved),
                ("unit", restore(p, step["solution"])),
                ("hard", restore(p, w)),
            ):
                counts.update({arm + "_" + k: v for k, v in guard(p, q, ops).items()})
    print(n, "events", len(seen), "images", len(distinct), "distinct requests")
    print(dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
