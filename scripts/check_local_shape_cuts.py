"""Trace initial and surviving cutting failures after successful directed checks."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_local_shape_prior import BLIND, GRADE, SEED
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest
from score_stitch_program import parse_output

from sewable.gen.stitch_program import compact


def run(root):
    private(root)
    study = root / "shape_prior_execution_v2"
    if (
        digest(study / "all/done.json")
        != "5c9588744ee21d2c0eb53b5dd47c9b80288b5573c2ae29322f677add559f755d"
    ):
        raise ValueError("Execution changed")
    _, idx = inputs(study, "all", "execute_local_shape_prior")
    for subset in ("all", "unseen"):
        c = Counter()
        for i in range(1, 501):
            z = checked(study, idx, i)
            if subset == "unseen" and not z[subset]:
                continue
            r = z["role"]["original"]
            if not r["complete"]:
                continue
            c["complete"] += 1
            if not r["directed"] or not r["t1_fail"]:
                continue
            c["blocked"] += 1
            c["program_and_self"] += r["self_pass"] * r["full_rule"]
            c["t2"] += r["t2"]
            d, v, b, sol = [
                checked(root / k, {f"case_{i:03d}.json": z["input"][j]}, i)
                for j, k in (
                    (0, BLIND[0][0]),
                    (1, BLIND[1][0]),
                    (3, GRADE[0]),
                    (4, "shape_prior_solve_v2"),
                )
            ]
            c["linear_feasible"] += b["scores"]["role"]["feasible"]
            j = d["entries"][d["runs"][SEED]["original"]]["draft"]
            orig, base = [
                parse_output(compact(p["geometry"]), "geometry")[0]
                for p in (d["drawings"][j], v["drawings"]["role"])
            ]
            after = restore(base, **sol["solutions"]["original"]["step"])
            prev, initial, post = map(failures, (orig, base, after))
            if not post or post - initial:
                raise ValueError("Inconsistent cuts")
            for key, n in post.items():
                c["final_" + key[1]] += n
                c["also_free_" + key[1]] += min(prev[key], n)
        print(subset, dict(c))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
