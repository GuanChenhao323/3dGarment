"""Factorial replay of emitted factors and measured lengths for intact matched gathers."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_frozen_repair import load_completed
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from sewable.check.seamline import seam_line_residual


def emitted(row):
    try:
        return relations(row["text"])
    except (KeyError, TypeError, ValueError, IndexError):
        return {}


def run(a):
    views = ("sparse", "pert")
    manifests, decoded, counts = {}, {}, Counter()
    for v in views:
        manifests[v], decoded[v] = load_completed(a.root / v)
    for key in ("ids", "revision", "adapter_sha256", "config_sha256"):
        if manifests["sparse"][key] != manifests["pert"][key]:
            raise ValueError("Different models or garment roster")
    cases = {}
    with (
        Path(manifests["sparse"]["records"]).open() as sf,
        Path(manifests["pert"]["records"]).open() as bf,
    ):
        ids = manifests["sparse"]["ids"]
        for rid, rs, rb in zip(
            ids, islice(sf, len(ids)), islice(bf, len(ids)), strict=True
        ):
            obs = [json.loads(x) for x in (rs, rb)]
            if (
                any(r["id"] != rid for r in obs)
                or obs[0]["images"] != obs[1]["images"]
                or obs[0]["messages"][-1] != obs[1]["messages"][-1]
            ):
                raise ValueError("Input identity, image or program differs")
            sizes = [oriented_lengths(json.loads(r["geometry_text"])) for r in obs]
            labels = [emitted(decoded[v][rid]) for v in views]
            stem = rid.split("__")[-1].split(":")[0] + ".json"
            passes = []
            for v in views:
                record = read(a.grades / v / stem)
                if record["id"] != rid:
                    raise ValueError("Wrong graded garment")
                passes.append(
                    {
                        pair(*k): (same, flag)
                        for k, kind, bad, pred, same, flag in record["arms"][
                            "generator"
                        ]["seams"]
                        if kind == "gather" and not bad
                    }
                )
            c = Counter()
            for k in passes[0].keys() & passes[1].keys():
                c["intact_both"] += 1
                if not all(m[k][0] for m in passes):
                    continue
                c["correct_type_direction_both"] += 1
                ops = [m[k][0] for m in labels]
                if any(op[:3] != ops[0][:3] for op in ops):
                    raise ValueError("Direction mismatch")
                e = tuple(map(tuple, ops[0][1:3]))
                for i, geo in enumerate(views):
                    for j, pred in enumerate(views):
                        bad = seam_line_residual("gather", *sizes[i][e], ops[j][3]) > 3
                        if i == j and bool(bad) != passes[i][k][1]:
                            raise ValueError("Official decision failed replay")
                        c[f"{geo}_lengths_{pred}_factor_false_alarms"] += int(bad)
                c["unchanged_factor"] += int(ops[0][3] == ops[1][3])
            counts.update(c)
            cases[rid] = dict(c)
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "grades": [digest(a.grades / v / "summary.json") for v in views],
            "counts": dict(counts),
            "case_counts": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "grades", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
