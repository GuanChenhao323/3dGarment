"""Reconcile every case with the structural audit before publishing aggregates."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from score_incidence_rules import METHODS
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

STATES = ("ok", "generation_rejected", "no_match", "relation_rejected", "solver_failed")
FIELDS = (
    "t2",
    "complete",
    "strict",
    "directed",
    "exact_directed",
    "exact",
    "n_pred",
    "n_gt",
    "matched",
    "correct",
    "gather",
    "gather_correct",
    "over",
    "fixed",
    "harmed",
    "moved",
    "blocked",
    "ceiling",
    "exact_ceiling",
    "t0_fail",
    "t1_fail",
)
METRICS = ("t2", "strict", "directed", "exact_directed", "iou", "f1")


def check(row, raw, audit):
    if row["status"] not in STATES:
        raise ValueError("Unknown status")
    if any(
        row[k] != raw[k]
        for k in (
            "n_gt",
            "n_pred",
            "exact",
            "matched",
            "complete",
            "blocked",
            "ceiling",
            "exact_ceiling",
            "gather",
        )
    ):
        raise ValueError("Regraded prediction")
    if int(row["n_gt"]) != int(audit["target"]):
        raise ValueError("Wrong reference")
    if row["status"] not in ("ok", "no_match"):
        if any(float(row[k]) for k in METRICS):
            raise ValueError("Invalid pass")
        return
    for k, z in (("n_pred", "pred"), ("exact", "exact")):
        if row[k] != audit[z]:
            raise ValueError("Graph changed")
    n = int(row["matched"])
    complete = int(int(row["n_pred"]) == int(row["n_gt"]) == n > 0)
    bad = int(row["over"])
    ceiling = int(complete and not int(row["blocked"]))
    exact = int(row["exact"])
    if (
        int(row["complete"]) != complete
        or int(row["strict"]) != complete * int(row["t2"])
        or int(row["directed"]) != int(complete and not bad)
        or int(row["exact_directed"]) != exact * int(row["directed"])
        or int(row["ceiling"]) != ceiling
        or int(row["exact_ceiling"]) != exact * ceiling
    ):
        raise ValueError("Inconsistent binary result")
    if (
        not 0 <= int(row["blocked"]) <= bad <= n
        or bad != int(raw["over"]) - int(row["fixed"]) + int(row["harmed"])
        or float(row["motion"]) > 10.00001
        or any(not 0 <= float(row[k]) <= 1 for k in ("iou", "f1"))
        or (not n and int(row["t2"]))
    ):
        raise ValueError("Invalid residual or motion")


def summarize(scores, structure, out, pilot):
    n = 32 if pilot else 500
    cases = rows(scores / "scores.csv")
    lookup = [r for r in rows(structure / "rows.csv") if r["method"] == "joint"]
    if (
        read(scores / "protocol.json")["pilot"] != pilot
        or digest(structure / "rows.csv") != read(structure / "protocol.json")["rows"]
        or [int(r["rank"]) for r in lookup] != list(range(1, n + 1))
        or [(int(r["rank"]), r["method"]) for r in cases]
        != [(i, m) for i in range(1, n + 1) for m in METHODS]
    ):
        raise ValueError("Wrong cohort")
    tab = {(int(r["rank"]), r["method"]): r for r in cases}
    for i, meta in enumerate(lookup, 1):
        evidence = read(scores / f"case_{i:03d}.json")
        for row, m in zip(evidence["rows"], METHODS, strict=True):
            rec = tab[i, m]
            if {k: str(v) if v is not None else "" for k, v in row.items()} != rec:
                raise ValueError("Wrong trace")
            check(rec, tab[i, "raw"], meta)
            if rec["status"] in ("ok", "no_match"):
                trace = evidence["trace"]
                raw, bad, blocked = [
                    set(x) for x in (trace["before"], trace[m]["bad"], trace["blocked"])
                ]
                if (
                    not blocked <= bad
                    or len(trace["oracle"]) != row["matched"]
                    or (len(bad), len(raw - bad), len(bad - raw))
                    != (row["over"], row["fixed"], row["harmed"])
                ):
                    raise ValueError("Discrepant seam sets")
    totals = []
    contrasts = []
    for group in ("total", "seen", "unseen"):
        ids = [
            i
            for i, r in enumerate(lookup, 1)
            if group == "total" or int(r["unseen"]) == int(group == "unseen")
        ]
        if not ids:
            continue
        for m in METHODS:
            data = [tab[i, m] for i in ids]
            status = Counter(r["status"] for r in data)
            cds = [float(r["cd_mm"]) for r in data if r["cd_mm"]]
            totals.append(
                {
                    "support": group,
                    "method": m,
                    "n": len(ids),
                    **{k: status[k] for k in STATES},
                    **{k: sum(int(r[k]) for r in data) for k in FIELDS},
                    **{
                        k + "_ppm": round(1e6 * np.mean([float(r[k]) for r in data]))
                        for k in ("iou", "f1")
                    },
                    "cd_n": len(cds),
                    "cd_um": round(1000 * np.mean(cds)) if cds else 0,
                    "max_um": round(1000 * max(float(r["motion"] or 0) for r in data)),
                }
            )
        pairs = [(m, k) for m in METHODS if m != "visual_program" for k in METRICS]
        delta = np.array(
            [
                [
                    float(tab[i, "visual_program"][k]) - float(tab[i, m][k])
                    for m, k in pairs
                ]
                for i in ids
            ]
        )
        for (m, k), d, (mean, lo, hi) in zip(
            pairs, delta.T, interval(delta), strict=True
        ):
            contrasts.append(
                {
                    "support": group,
                    "baseline": m,
                    "metric": k,
                    "n": len(ids),
                    "gain": int((d > 0).sum()),
                    "loss": int((d < 0).sum()),
                    "delta_ppm": mean,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                }
            )
    out.mkdir(exist_ok=False, parents=True)
    write(out / "summary.csv", totals)
    write(out / "contrasts.csv", contrasts)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(scores / "scores.csv"),
            "structure": digest(structure / "rows.csv"),
            "draws": 10000,
            "seed": 1212,
        },
    )
    print("reconciled", len(cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scores", "structure", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pilot", action="store_true")
    summarize(**vars(parser.parse_args()))
