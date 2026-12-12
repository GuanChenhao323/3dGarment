"""End-to-end grading of parallel drawings with crossed relation sources."""

import argparse
import json
from pathlib import Path

import numpy as np
from panel_slots import ARMS
from predict_stitch_program import digest, read, record_json
from score_anonymous import EFFECTS, KEYS, inventory, score
from score_coupled_images import cohort
from score_incidence_rules import METHODS
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

CONTRASTS = (
    [
        ("program", "visual_program", a, m)
        for a, m in (
            ("plain", "raw"),
            ("plain", "equal"),
            ("geometry", "visual_geometry"),
        )
    ]
    + [("program", "raw", a, "raw") for a in ("plain", "geometry")]
    + [
        (a, "visual_program", a, m)
        for a in ARMS
        for m in ("raw", "equal", "visual_geometry", "declared")
    ]
)


def inputs(paired, refs, predictions):
    cfg = read(predictions / "protocol.json")
    done = read(predictions / "done.json")
    n = 32 if cfg["pilot"] else 500
    files = {f"{a}/case_{i:03d}.json" for a in ARMS for i in range(1, n + 1)}
    if (
        cfg["code"] != digest(Path(__file__).with_name("predict_slots.py"))
        or cfg["paired"] != digest(paired / "paired.json")
        or done["source"] != digest(predictions / "protocol.json")
        or any(
            digest(Path(__file__).with_name(f + ".py")) != v
            for f, v in cfg["helpers"].items()
        )
        or set(done["files"]) != files
        or any(digest(predictions / f) != v for f, v in done["files"].items())
    ):
        raise ValueError("Changed proposals")
    train, keys = inventory(paired, cfg["pilot"])
    cases = cohort(paired, refs)[:n]
    if len({r["design_id"] for r in cases} - train) != n:
        raise ValueError("Wrong cohort")
    unseen = [
        int(contour_key(*structure(json.loads(r["geometry_text"]))) not in keys)
        for r in cases
    ]
    if n == 500 and sum(unseen) != 111:
        raise ValueError("Wrong support")
    return cases, keys, unseen


def summarize(data):
    if [r["rank"] for r in data] != list(range(1, len(data) + 1)):
        raise ValueError("Rank mismatch")
    table = []
    contrasts = []
    for s in ("total", "seen", "unseen"):
        part = [r for r in data if s == "total" or r["unseen"] == int(s == "unseen")]
        n = len(part)
        if not n:
            continue
        for a in ARMS:
            for m in METHODS:
                totals = {k: sum(r[a][m][k] for r in part) for k in KEYS}
                if (
                    sum(
                        totals[k]
                        for k in (
                            "valid",
                            "generation_rejected",
                            "relation_rejected",
                            "solver_failed",
                        )
                    )
                    != n
                ):
                    raise ValueError("Missing design")
                for k in ("iou_ppm", "f1_ppm"):
                    totals[k] = round(totals[k] / n)
                totals["cd_um"] = (
                    round(totals["cd_um"] / totals["valid"]) if totals["valid"] else ""
                )
                table.append({"support": s, "n": n, "arm": a, "method": m, **totals})
        for a, m, b, u in CONTRASTS:
            d = np.array(
                [
                    [
                        (r[a][m][k] - r[b][u][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in EFFECTS
                    ]
                    for r in part
                ]
            )
            for k, v, (avg, lo, hi) in zip(EFFECTS, d.T, interval(d), strict=True):
                contrasts.append(
                    {
                        "support": s,
                        "n": n,
                        "arm": a,
                        "method": m,
                        "control": b,
                        "baseline": u,
                        "metric": k,
                        "higher": int((v > 0).sum()),
                        "lower": int((v < 0).sum()),
                        "tied": int((v == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return table, contrasts


def run(paired, refs, predictions, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, keys, unseen = inputs(paired, refs, predictions)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(predictions / "done.json"),
            "refs": digest(refs),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "score_anonymous",
                    "score_incidence_rules",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                    "stitch_topology",
                    "score_coupled_images",
                    "summarize_visual_mates",
                )
            },
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "transfer": digest(Path("sewable/eval/sewability.py")),
        },
    )
    data = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            row = {"rank": i, "unseen": unseen[i - 1], "paths": {}}
            for a in ARMS:
                obj = read(predictions / a / path.name)
                row[a], row["paths"][a] = score(i, obj["draw"], obj["rules"], c, keys)
            record_json(path, json.loads(compact(row)))
        saved = read(path)
        if saved["rank"] != i or saved["unseen"] != unseen[i - 1]:
            raise ValueError("Resume mismatch")
        saved.pop("paths")
        data.append(saved)
        if i % 8 == 0:
            print(i, flush=True)
    table, diffs = summarize(data)
    d = out / ("first" if first else "all")
    d.mkdir(exist_ok=False)
    write(d / "summary.csv", table)
    write(d / "contrasts.csv", diffs)
    print("complete", len(data), len(table), len(diffs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "predictions", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
