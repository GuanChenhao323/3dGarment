"""Pair the original 8B passes with final per-drawing fidelity before aggregation."""

import argparse
import csv
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_supervision as store
from experiments.structure import fidelity_survival as core

STUDY = "fidelity_survival"
SPEC = Path("docs/fidelity-survival.md")
ARCHIVE = "construction_mixture_grade"
HISTORY = "9998cb35d8cc852792e49aa04efde1ff4138f3a59b12b4835f6d3a6778788f79"
LOOKUP = Path("reports/paired8_lookup_scores.csv")
SOURCE = Path("reports/paired8_generation_scores.csv")
METHOD = "program_emitted"
RAW = "geometry_raw"
CONTROLS = (
    RAW,
    "geometry_equal",
    "geometry_procedure",
    "program_equal",
    "program_procedure",
)
AXES = ("iou_ppm", "f1_ppm")
PASS = ("t2", "strict", "verified", "joint")


def fields(k):
    return PASS[:2] if k == RAW else PASS


def values(row, k):
    return [row[m] for m in (*fields(k), *AXES)]


def verify(rows):
    def read_table(path):
        with path.open(encoding="ascii", newline="") as f:
            return {
                r["method"]: r
                for r in csv.DictReader(f)
                if r.get("support", "all") == "all"
            }

    source = read_table(SOURCE)
    lookup = read_table(LOOKUP)
    for k in (METHOD, *CONTROLS):
        ref = source[k] if k == RAW else lookup[k]
        tab = np.array([values(r["results"][k], k) for r in rows], dtype=np.int64)
        if len(tab) != int(ref["n"]) or np.any(np.diff(tab[:, :-2], axis=1) > 0):
            raise ValueError("Population or pass nesting")
        for col, m in zip(tab.T, (*fields(k), *AXES), strict=True):
            if m in AXES:
                if abs(col.mean() - int(ref[m])) > 1:
                    raise ValueError((k, m, "Mean fidelity changed"))
            elif col.sum() != int(ref[m]):
                raise ValueError((k, m, "Pass count changed"))


def tables(rows):
    verify(rows)
    labels = [r["group"] for r in rows]
    totals = []
    cells = []
    intervals = []
    deltas = []
    for k in CONTROLS:
        for m in fields(k):

            def matrix(name, m=m):
                return np.array(
                    [[r["results"][name][t] for t in (m, *AXES)] for r in rows],
                    dtype=np.int64,
                )

            a, b = matrix(METHOD), matrix(k)
            tag = {"control": k, "criterion": m}
            totals.append({**tag, **core.compare(a, b)})
            cells.extend({**tag, **u} for u in core.grid(a, b))
            for metric, difference in (
                ("pass", a[:, 0] - b[:, 0]),
                ("area", core.contributions(a, b) / core.UNIT**2),
            ):
                intervals.append({**tag, "metric": metric})
                deltas.append(difference)
    for tag, r in zip(intervals, cluster(labels, np.column_stack(deltas)), strict=True):
        if r["groups"] != 325:
            raise ValueError("Changed grouping")
        tag.update(
            {
                k: r[k]
                for k in (
                    "groups",
                    "largest",
                    "delta_ppm",
                    "equal_ppm",
                    "lo_ppm",
                    "hi_ppm",
                )
            }
        )
    return {
        "fidelity_survival.csv": totals,
        "fidelity_grid.csv": cells,
        "fidelity_intervals.csv": intervals,
    }


def run(root, val, adr, refs, paired, full, published):
    store.old.private(root)
    hashes, get, raw, cases, _, ref = load_sources(val, adr, refs)
    src = read(root / ARCHIVE / "protocol.json")
    score = digest(val / "grade/scores.csv")
    # The 8B manifest seals its parent while changing model and training fields.
    adapter = val.parent / "paired"
    parent_cfg = read(paired / "paired.json")
    adapter_cfg = read(adapter / "paired.json")
    if (
        read(val / "graded.json")["scores"] != score
        or src["refs"] != digest(refs)
        or src["paired"] != digest(paired / "paired.json")
        or src["paired"] != adapter_cfg["paired_source"]
        or parent_cfg["val"] != adapter_cfg["val"]
        or parent_cfg["splits"] != adapter_cfg["splits"]
        or any(
            digest(directory / (kind + ".val.jsonl"))
            != parent_cfg["val"][kind]["sha256"]
            for kind in ("geometry", "program")
            for directory in (paired, adapter)
        )
    ):
        raise ValueError("Inconsistent cohort")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {ARCHIVE: HISTORY},
        "scores": score,
        "drawing": hashes,
        "refs": src["refs"],
        "paired": src["paired"],
        "adapter": digest(adapter / "paired.json"),
        "public": [digest(k) for k in (LOOKUP, SOURCE)],
        "modules": [digest(Path(k.__file__)) for k in (core, store)],
        "helpers": signature(
            (
                "paired8_transfer",
                "cluster_plan_rules",
                "project_stitch_addresses",
                "score_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        (hist,) = items
        _, grade, dep = get(i)
        if hist["rank"] != i or any(
            cases[i - 1][k] != ref[i - 1][k]
            for k in ("design_id", "garment_id", "images")
        ):
            raise ValueError("Mismatched design")
        b = grade["results"]
        results = {
            k: {m: b[k][m] for m in (*PASS, *AXES)} for k in (METHOD, *CONTROLS[1:])
        }
        x = raw[i, "geometry"]
        if (
            int(x["complete"]) != b["geometry_equal"]["complete"]
            or int(x["n_gt"]) != b["geometry_equal"]["n_gt"]
        ):
            raise ValueError("Initial correspondence changed")
        results[RAW] = {
            **{m: int(x[m]) for m in PASS[:2]},
            **{m + "_ppm": round(float(x[m]) * core.UNIT) for m in ("iou", "f1")},
        }
        return {"group": hist["group"], "results": results, "matched": dep}

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs", "paired"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
