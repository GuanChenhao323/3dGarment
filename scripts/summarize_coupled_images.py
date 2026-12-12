"""Aggregate paired image-only diagnostics by design, preserving incomplete correspondences."""

import argparse
from pathlib import Path

import numpy as np
from couple_image_drawings import ARMS
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import FIELDS, MODES
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

COMMON = ["matched", "complete", "before", "valid", "drawing_failed", "rejected", "solver_failed", "no_match", "blocked", "ceiling", "draft_over", "over", "fixed", "harmed", "t2", "directed", "cut_directed", "t1_fail"]
SIZES = ["drawing_max", "motion_um"]
SHAPE = [k for k in FIELDS if k not in ("iou_ppm", "f1_ppm", "cd_um")]
METRICS = ["iou_ppm", "f1_ppm", "cd_um"]
PAIRS = [(("coupled", m), ("independent", m)) for m in ARMS] + [
    (("coupled", "visual_program"), ("coupled", m)) for m in ARMS[:-1]
]


def check(r):
    if r["valid"] + r["drawing_failed"] + r["rejected"] + r["solver_failed"] != 1:
        raise ValueError("Lost or double counted outcome")
    if (
        r["directed"] > r["ceiling"]
        or r["ceiling"] > r["complete"]
        or r["cut_directed"] != r["directed"] * (1 - r["t1_fail"])
        or r["motion_um"] > 10000
        or r["drawing_max"] > 42
    ):
        raise ValueError("Invalid endpoint")
    if not r["valid"]:
        if any(r[k] for k in ("t2", "directed", "cut_directed")):
            raise ValueError("Invalid success")
        return
    if (
        r["over"] != r["before"] - r["fixed"] + r["harmed"]
        or r["over"] < r["blocked"]
        or r["over"] > r["matched"]
        or r["directed"] != int(r["complete"] and not r["over"])
        or r["no_match"] != int(not r["matched"])
        or (r["no_match"] and r["t2"])
    ):
        raise ValueError("Inconsistent frozen counts")


def merge(r, shape):
    if r["valid"] != int(shape["valid"]):
        raise ValueError("Inconsistent validity")
    r.update({k: int(shape[k]) for k in FIELDS})
    if not r["valid"]:
        if any(r[k] for k in FIELDS):
            raise ValueError("Invalid design has a shape score")
        return
    shared = r["same_match"] + r["reassigned"]
    if (
        r["matched"] != shared + r["lost"]
        or r["post_matched"] != shared + r["gained"]
        or r["stable_directed"]
        != int(r["directed"] and r["post_directed"] and r["matched"] == r["same_match"])
        or r["stable_cut"] != r["stable_directed"] * (1 - r["t1_fail"])
    ):
        raise ValueError("Invalid identity accounting")


def load(old, score, structure, rematch, pilot):
    n = 8 if pilot else 500
    file = "pilot.csv" if pilot else "scores.csv"
    cfg = read(score / "protocol.json")
    if (
        cfg["old"] != digest(old / "scores.csv")
        or digest(structure / "rows.csv") != read(structure / "protocol.json")["rows"]
        or (
            rematch
            and read(rematch / "protocol.json")["score"]
            != digest(score / "protocol.json")
        )
    ):
        raise ValueError("Changed manifests")
    meta = [r for r in rows(structure / "rows.csv") if r["method"] == "joint"]
    if [int(r["rank"]) for r in meta] != list(range(1, 501)) or sum(
        int(r["unseen"]) for r in meta
    ) != 111:
        raise ValueError("Wrong structure split")
    olddata = {(int(r["rank"]), r["method"]): r for r in rows(old / "scores.csv")}
    scored = rows(score / file)
    if [(int(r["rank"]), r["method"]) for r in scored] != [
        (i, m) for i in range(1, n + 1) for m in ARMS
    ]:
        raise ValueError("Unpaired rows")
    shapes = rows(rematch / file) if rematch else []
    post = {(int(r["rank"]), r["mode"], r["method"]): r for r in shapes}
    if rematch and len(shapes) != len(post) or rematch and len(post) != n * 6:
        raise ValueError("Invalid shape cohort")
    data = {(mode, m): [] for mode in MODES for m in ARMS}
    for s in scored:
        i, m = int(s["rank"]), s["method"]
        a = olddata[i, m]
        if a["status"] not in ("ok", "no_match") or int(a["exact"]) != int(
            meta[i - 1]["exact"]
        ):
            raise ValueError("Unexpected archived case")
        b = {k: int(s[k]) for k in COMMON + SIZES}
        r = {k: int(a[k]) for k in COMMON if k in a}
        r.update(
            valid=1,
            drawing_failed=0,
            rejected=0,
            no_match=int(a["status"] == "no_match"),
            drawing_max=0,
            motion_um=round(1000 * float(a["motion"])),
            before=int(olddata[i, "raw"]["over"]),
            draft_over=int(olddata[i, "raw"]["over"]),
            cut_directed=r["directed"] * (1 - r["t1_fail"]),
        )
        if any(r[k] != b[k] for k in ("matched", "before", "complete")):
            raise ValueError("Changed comparison")
        for mode, record in zip(MODES, (r, b), strict=True):
            check(record)
            if rematch:
                merge(record, post[i, mode, m])
            data[mode, m].append(record)
    return data, np.array([int(r["unseen"]) for r in meta[:n]], bool)


def aggregate(data, unseen, shape):
    totals = []
    contrasts = []
    metrics = (
        [
            "post_complete",
            "post_directed",
            "stable_directed",
            "stable_cut",
            "lost",
            "reassigned",
            "iou_ppm",
            "f1_ppm",
        ]
        if shape
        else [
            "t2",
            "directed",
            "cut_directed",
            "t1_fail",
            "over",
            "fixed",
            "harmed",
            "blocked",
        ]
    )
    for support, mask in (
        ("total", np.ones_like(unseen)),
        ("seen", ~unseen),
        ("unseen", unseen),
    ):
        n = int(mask.sum())
        if not n:
            continue
        groups = {}
        for (mode, m), cases in data.items():
            if len(cases) != len(mask):
                raise ValueError("Lost designs")
            g = {k: np.array([x[k] for x in cases])[mask] for k in cases[0]}
            groups[mode, m] = g
            row = {"support": support, "mode": mode, "method": m, "n": n}
            row.update(
                {
                    k: int(g[k].sum())
                    for k in (["valid", "matched"] + SHAPE if shape else COMMON)
                }
            )
            if shape:
                for k in METRICS:
                    values = g[k][g["valid"] == 1] if k == "cd_um" else g[k]
                    row[k] = round(values.mean()) if len(values) else ""
            else:
                row.update({k: int(g[k].max()) for k in SIZES})
            totals.append(row)
        for a, b in PAIRS:
            names = [
                k
                for k in metrics
                if k
                in (
                    "t2",
                    "directed",
                    "cut_directed",
                    "stable_cut",
                    "post_complete",
                    "post_directed",
                    "stable_directed",
                    "iou_ppm",
                    "f1_ppm",
                )
                or (groups[a]["valid"].all() and groups[b]["valid"].all())
            ]
            delta = np.column_stack(
                [
                    (groups[a][k] - groups[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                    for k in names
                ]
            )
            for k, d, (mu, lo, hi) in zip(names, delta.T, interval(delta), strict=True):
                contrasts.append(
                    {
                        "support": support,
                        "mode_a": a[0],
                        "method_a": a[1],
                        "mode_b": b[0],
                        "method_b": b[1],
                        "metric": k.removesuffix("_ppm"),
                        "n": n,
                        "higher": int((d > 0).sum()),
                        "lower": int((d < 0).sum()),
                        "tied": int((d == 0).sum()),
                        "ppm": mu,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return totals, contrasts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "score", "structure", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rematch", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    data, u = load(a.old, a.score, a.structure, a.rematch, a.pilot)
    totals, contrasts = aggregate(data, u, bool(a.rematch))
    a.out.mkdir(exist_ok=False, parents=True)
    file = "pilot.csv" if a.pilot else "scores.csv"
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "score": digest(a.score / file),
            "structure": digest(a.structure / "rows.csv"),
            "shape": digest(a.rematch / file) if a.rematch else None,
        },
    )
    write(a.out / "summary.csv", totals)
    write(a.out / "contrasts.csv", contrasts)
