"""Replay crossed solver interventions on two structures selected from the same image."""

import argparse
import json
from pathlib import Path

import numpy as np
from grade_fragments import MODES, checked
from predict_stitch_program import digest, read, record_json
from score_anonymous import EFFECTS, KEYS, score
from score_incidence_rules import METHODS
from score_slots import inputs
from seam_fragments import signature
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

PAIRS = [("mixed", a, "whole", a) for a in METHODS] + [
    (mode, "visual_program", mode, m)
    for mode in MODES
    for m in METHODS
    if m != "visual_program"
]


def summarize(rows):
    if not rows or [r["rank"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Incomplete ranks")
    totals = []
    effects = []
    for subset in ("total", "seen", "unseen"):
        group = [
            r
            for r in rows
            if subset == "total" or r["unseen"] == int(subset == "unseen")
        ]
        n = len(group)
        if not n:
            continue
        for mode in MODES:
            for method in METHODS:
                t = {k: sum(r[mode][method][k] for r in group) for k in KEYS}
                if (
                    sum(
                        t[k]
                        for k in (
                            "valid",
                            "generation_rejected",
                            "relation_rejected",
                            "solver_failed",
                        )
                    )
                    != n
                ):
                    raise ValueError("Missing failure")
                for k in ("iou_ppm", "f1_ppm"):
                    t[k] = round(t[k] / n)
                t["cd_um"] = round(t["cd_um"] / t["valid"]) if t["valid"] else ""
                totals.append(dict(support=subset, mode=mode, method=method, n=n, **t))
        for a, m, b, v in PAIRS:
            diff = np.array(
                [
                    [
                        (r[a][m][k] - r[b][v][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in EFFECTS
                    ]
                    for r in group
                ]
            )
            for k, col, (avg, lo, hi) in zip(
                EFFECTS, diff.T, interval(diff), strict=True
            ):
                effects.append(
                    {
                        "support": subset,
                        "mode": a,
                        "method": m,
                        "control": b,
                        "baseline": v,
                        "metric": k,
                        "n": n,
                        "higher": int((col > 0).sum()),
                        "lower": int((col < 0).sum()),
                        "tied": int((col == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return totals, effects


def evaluate_row(i, obj, case, keys, unseen):
    row = {"rank": i, "unseen": unseen, "paths": {}}
    for mode in MODES:
        r = obj[mode]
        if mode == "mixed" and r["mean"] == obj["whole"]["mean"]:
            if any(r[k] != obj["whole"][k] for k in ("draw", "rules")):
                raise ValueError("Different redraw")
            row["mixed"] = row["whole"]
            row["paths"]["mixed"] = {"reuse": "whole"}
        else:
            row[mode], row["paths"][mode] = score(i, r["draw"], r["rules"], case, keys)
    return row


def run(paired, refs, baseline, pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    checked(baseline, pred)
    cases, keys, unseen = inputs(paired, refs, baseline)
    g = read(grade / "protocol.json")
    if (
        g["pred"] != digest(pred / "done.json")
        or g["code"] != digest(Path(__file__).with_name("grade_fragments.py"))
        or g["refs"] != digest(refs)
        or g["baseline"] != digest(baseline / "done.json")
    ):
        raise ValueError("Different grade")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(grade / "protocol.json"),
            "helpers": signature(
                (
                    "score_slots",
                    "score_anonymous",
                    "score_incidence_rules",
                    "score_coupled_images",
                    "stitch_topology",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                    "summarize_visual_mates",
                    "seam_fragments",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "transfer": digest(Path("sewable/eval/sewability.py")),
        },
    )
    rows = []
    for i, case in enumerate(cases[:8] if first else cases, 1):
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            row = evaluate_row(i, read(pred / path.name), case, keys, unseen[i - 1])
            record_json(path, json.loads(compact(row)))
        saved = read(path)
        direct = read(grade / path.name)
        if (
            saved["rank"] != i
            or saved["unseen"] != unseen[i - 1]
            or any(saved[m]["raw"]["exact"] != direct[m]["exact"] for m in MODES)
        ):
            raise ValueError("Inconsistent graph counts")
        saved.pop("paths")
        rows.append(saved)
        if i % 8 == 0:
            print(i, flush=True)
    totals, effects = summarize(rows)
    d = out / ("first" if first else "all")
    d.mkdir()
    write(d / "summary.csv", totals)
    write(d / "contrasts.csv", effects)
    print("complete", len(rows), len(totals), len(effects), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "baseline", "pred", "grade", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
