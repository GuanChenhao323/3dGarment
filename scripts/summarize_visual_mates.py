"""Average fixed-seed paired effects within each design before resampling designs."""

import argparse
import csv
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json

SEEDS = (1212, 1213, 1214)
ARMS = ("geometry", "program")
VIEWS = ("blind", "visual", "shift")
KINDS = ("all", "seam_equal", "ease", "gather")
STAGES = ("prior", "project", "factor", "oracle")
KEYS = (
    "n",
    "class_ok",
    "kind_ok",
    "gather_pred",
    "gather_true",
    "gather_match",
    "gather_close",
    "fix",
    "harm",
)
PAIRS = (
    ("visual_program_project", "visual_geometry_prior"),
    ("visual_program_project", "visual_geometry_project"),
    ("visual_program_prior", "visual_geometry_prior"),
    ("visual_program_project", "visual_program_prior"),
    ("visual_geometry_project", "visual_geometry_prior"),
    ("visual_program_project", "blind_program_project"),
    ("visual_program_project", "shift_program_project"),
    ("visual_geometry_prior", "blind_geometry_prior"),
    ("visual_geometry_prior", "shift_geometry_prior"),
    ("visual_program_factor", "visual_program_project"),
    ("visual_program_oracle", "visual_program_factor"),
)


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load(fit, score, seeds, pilot):
    records = {}
    common = None
    size = 32 if pilot else 500
    protocol = []
    for seed in seeds:
        name = "pilot" if pilot else str(seed)
        path = score / name
        metadata = read(path / "protocol.json")
        info = read(fit / name / "protocol.json")
        if (
            info["pilot"] != pilot
            or info["seed"] != seed
            or metadata["fit"] != digest(fit / name / "protocol.json")
        ):
            raise ValueError("Wrong evaluation")
        keys = [
            {k: v for k, v in info.items() if k != "seed"},
            metadata["code"],
            metadata["metrics"],
            metadata["support"],
        ]
        if common is not None and common != keys:
            raise ValueError("Inputs or code changed")
        common = keys
        protocol.append(digest(path / "counts.csv"))
        with (path / "counts.csv").open() as f:
            for r in csv.DictReader(f):
                row = {
                    k: float(v) if k.endswith("_mae") or k == "gather_abs" else int(v)
                    for k, v in r.items()
                    if k not in ("arm", "view", "kind")
                }
                key = seed, r["view"], r["arm"], row["rank"], r["kind"]
                if (
                    key in records
                    or row["fix"] - row["harm"]
                    != row["project_both"] - row["prior_both"]
                ):
                    raise ValueError("Duplicate or inconsistent outcome")
                for stage in STAGES:
                    hit, valid, both = [
                        row[stage + "_" + k] for k in ("hit", "valid", "both")
                    ]
                    if not 0 <= both <= min(hit, valid) <= max(hit, valid) <= row["n"]:
                        raise ValueError("Invalid score")
                records[key] = row
    expected = {
        (s, v, a, i, k)
        for s in seeds
        for v in VIEWS
        for a in ARMS
        for i in range(1, size + 1)
        for k in KINDS
    }
    if set(records) != expected:
        raise ValueError("Missing design")
    for i in range(1, size + 1):
        for kind in KINDS:
            group = [
                records[s, v, a, i, kind] for s in seeds for v in VIEWS for a in ARMS
            ]
            if len({(r["n"], r["seen"], r["gather_true"]) for r in group}) != 1:
                raise ValueError("Different cohort")
        for s in seeds:
            for v in VIEWS:
                for a in ARMS:
                    head, *parts = [records[s, v, a, i, k] for k in KINDS]
                    if any(
                        head[k] != sum(x[k] for x in parts)
                        for k in (*KEYS, *(t + "_both" for t in STAGES))
                    ):
                        raise ValueError("Class totals disagree")
    return records, protocol


def interval(values):
    # Rows are designs. Columns are contrasts. A shared sample preserves pairing.
    rng = np.random.default_rng(1212)
    samples = np.concatenate(
        [
            values[rng.integers(len(values), size=(100, len(values)))].mean(axis=1)
            for _ in range(100)
        ]
    )
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return np.rint(np.stack([values.mean(axis=0), lo, hi], axis=1) * 1e6).astype(int)


def summarize(fit, score, out, pilot):
    seeds = SEEDS[:1] if pilot else SEEDS
    data, hashes = load(fit, score, seeds, pilot)
    tables = []
    comparisons = []
    for support, flag in (("total", None), ("seen", 1), ("unseen", 0)):
        for kind in KINDS:
            ranks = [
                i
                for (s, v, a, i, k), r in data.items()
                if s == seeds[0]
                and v == "blind"
                and a == "geometry"
                and k == kind
                and r["n"]
                and (flag is None or r["seen"] == flag)
            ]
            if not ranks:
                continue
            meta = {"support": support, "kind": kind, "designs": len(ranks)}
            p = {}
            for v in VIEWS:
                for a in ARMS:
                    for s in seeds:
                        group = [data[s, v, a, i, kind] for i in ranks]
                        sums = {k: sum(r[k] for r in group) for k in group[0]}
                        if (
                            support == "total"
                            and kind == "all"
                            and sums["n"] != (656 if pilot else 12022)
                        ):
                            raise ValueError("Different cross-panel count")
                        base = {
                            **meta,
                            "view": v,
                            "arm": a,
                            "seed": s,
                            **{k: sums[k] for k in KEYS},
                            "gather_abs_micro": round(sums["gather_abs"] * 1e6),
                        }
                        for stage in STAGES:
                            name = v + "_" + a + "_" + stage
                            p.setdefault(name, []).append(
                                np.array([r[stage + "_both"] / r["n"] for r in group])
                            )
                            tables.append(
                                {
                                    **base,
                                    "stage": stage,
                                    **{
                                        k: sums[stage + "_" + k]
                                        for k in ("both", "hit", "valid", "large")
                                    },
                                    "mae_um": round(
                                        sums[stage + "_mae"] * 1000 / sums["n"]
                                    ),
                                }
                            )
            diff = np.array([np.stack(p[a]) - np.stack(p[b]) for a, b in PAIRS])
            ci = interval(diff.mean(axis=1).T)
            for (method, baseline), bounds, by_seed in zip(
                PAIRS, ci, diff, strict=True
            ):
                comparisons.append(
                    {
                        **meta,
                        "method": method,
                        "baseline": baseline,
                        **dict(
                            zip(
                                ("mean_ppm", "lo_ppm", "hi_ppm"),
                                map(int, bounds),
                                strict=True,
                            )
                        ),
                        **{
                            str(s): round(x * 1e6)
                            for s, x in zip(seeds, by_seed.mean(axis=1), strict=True)
                        },
                    }
                )
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "hashes": hashes,
            "seeds": list(seeds),
            "draws": 10000,
        },
    )
    write(out / "summary.csv", tables)
    write(out / "contrasts.csv", comparisons)
    print(len(tables), len(comparisons))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "score", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    summarize(**vars(p.parse_args()))
