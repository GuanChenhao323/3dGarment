"""Trace the first replication garment gaining both a repaired and a broken join."""

import argparse
import json
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from infer_shared_construction_factors import oriented_lengths
from measure_secondary_gather_edit import decode
from repair_frozen_seam_memory import repair
from sewable.check.seamline import seam_line_residual
from sewable.gen.schema import text_to_pattern
from test_frozen_seam_memory import evaluate_view, parsed, read_view, write_records


def run(root, outcomes):
    rows = [json.loads(line) for line in outcomes.read_text().splitlines()]
    i = next(i for i, r in enumerate(rows)
             if all(r["arms"]["geometry_mod"][k] > r["arms"]["v2"][k] for k in ("recovered", "lost")))
    cm, cp = read_view(root / "pred_clean", 128)
    dm, dp = read_view(root / "pred_sparse", 128)
    def row_at(path):
        with Path(path).open() as stream:
            for n, line in enumerate(stream):
                if n == i:
                    return json.loads(line)
    cr, dr = row_at(cm["records"]), row_at(dm["records"])
    assert cr["id"] == dr["id"] == rows[i]["id"] == cp[i]["id"] == dp[i]["id"]
    clean, raw = (oriented_lengths(json.loads(r["geometry_text"])) for r in (cr, dr))
    decisions = evaluate_view(raw, parsed(dp[i]), write_records(clean, parsed(cp[i])))
    g = dr["geometry_text"]
    incoming, _, _ = text_to_pattern(dp[i]["text"], geometry_text=g)
    truth = cr["messages"][-1]["content"][0]["text"]
    pristine, graph = decode(truth, cr["geometry_text"])
    eligible = valid_seams(pristine, graph)[0]
    v2, mod = (repair(incoming, decisions[a]) for a in ("v2", "geometry_mod"))
    before, old, new = (valid_seams(p, graph)[0] for p in (incoming, v2, mod))
    program = relations(truth)
    example = dict(roster_position=i + 1, joins=[])
    for k in sorted((old ^ new) & eligible):
        op = program[k][0]
        edges = [tuple(ref) for ref in op[1:3]]
        def lengths(p):
            return [p.edge(e).length() for e in edges]
        def residual(p):
            return seam_line_residual(op[0], *lengths(p), op[3] if len(op) > 3 else None)
        example["joins"].append(dict(original_type=op[0], endpoints=edges,
            originally_broken=k not in before, passed_v2=k in old, passed_record=k in new,
            flagged_v2=decisions["v2"].get(k, (None, False))[1],
            flagged_record=decisions["geometry_mod"].get(k, (None, False))[1],
            damage_change_mm=np.round(np.subtract(lengths(incoming), lengths(pristine)), 3).tolist(),
            residual_before_v2_record_mm=[round(residual(p), 3) for p in (incoming, v2, mod)]))
    return example


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("outcomes", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.root, args.outcomes), indent=2))
