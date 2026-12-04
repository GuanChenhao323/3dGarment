"""Measure how mesh discretization and draping change the two paired original area ratios."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_frozen_native_side_intents import SIDES, samples
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from infer_missing_unilateral_amount_from_area import material
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import mesh_at, observe
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table


def analyze(a):
    reg = read(a.surfaces / "protocol.json")
    _, info = samples(a.clean)
    gids = list(info)
    scores = {
        int(r["rank"]): r
        for r in table(a.scores)
        if r["method"] == "draped_panels_ratio"
    }
    if sorted(scores) != sorted(reg["ranks"]):
        raise ValueError("Different registered design roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(a.surfaces / "protocol.json"),
            "scores": digest(a.scores),
            "script": digest(Path(__file__)),
            "include_cut_paper": a.include_cut_paper,
        },
    )
    rows = []
    for n in sorted(scores):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            folder = a.data.joinpath(*gids[n - 1].split("__"))
            sid = folder.name
            meta = reg["materials"][str(n)]
            spec = folder / (sid + "_specification.json")
            cfg = folder.parent / "dataset_properties_default_body.yaml"
            if digest(spec) != meta["source"] or digest(cfg) != meta["settings"]:
                raise ValueError("Source paper or resolution changed")
            doc = read(spec)
            with TemporaryDirectory(dir=a.out) as td:
                mesh = mesh_at(
                    doc, Path(td), sid, simulation_settings(cfg)["resolution_scale"]
                )
                obs = observe(mesh, folder, meta)
            flat, rest, drape = (
                v.reshape(2, 2) for v in (material(doc), obs["flat"], obs["drape"])
            )
            idx = SIDES.index(scores[n]["source_side"])
            pair = []
            for k, half in enumerate(("front", "back")):

                def differential(factors):
                    return float(np.log(factors[idx, k] / factors[1 - idx, k]))

                disc = differential(rest / flat)
                deform = differential(drape / rest)
                total = differential(drape / flat)
                if abs(disc + deform - total) > 1e-10:
                    raise ValueError("Inconsistent differential")
                pair.append(
                    {
                        "rank": n,
                        "half": half,
                        "mesh_log_ratio_error": disc,
                        "drape_log_ratio_change": deform,
                        "total_log_ratio_error": total,
                        "gathered_drape_rest": float(drape[idx, k] / rest[idx, k]),
                        "plain_drape_rest": float(drape[1 - idx, k] / rest[1 - idx, k]),
                    }
                )
                if a.include_cut_paper:
                    pair[-1].update(
                        gathered_drape_paper=float(drape[idx, k] / flat[idx, k]),
                        plain_drape_paper=float(drape[1 - idx, k] / flat[1 - idx, k]),
                    )
            atomic_table(dest, pair)
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clean", "data", "surfaces", "scores", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--include-cut-paper", action="store_true")
    analyze(p.parse_args())
