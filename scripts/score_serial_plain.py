"""Keep all images in paired comparisons to the plain geometry and pairing model."""

import argparse
import json
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from replay_t2_sources import read_inputs
from score_anonymous import EFFECTS, KEYS, inventory, score
from score_coupled_images import cohort
from score_incidence_rules import METHODS
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

ARMS = ("plain", "geometry", "program")
DIFFS = (
    [("program", "visual_program", "plain", m) for m in METHODS]
    + [("program", "raw", "plain", "raw"), ("program", "equal", "plain", "equal")]
    + [
        ("plain", "visual_program", "plain", m)
        for m in METHODS
        if m != "visual_program"
    ]
)


def sources(paired, refs, serial, grade, pred):
    meta = read(pred / "sealed.json")
    proof = read(pred / "done.json")
    ctrl = read(serial / "protocol.json")
    old = read(grade / "protocol.json")
    if (
        meta["paired"] != digest(paired / "paired.json")
        or ctrl["paired"] != meta["paired"]
        or ctrl["pilot"] != meta["pilot"]
        or meta["code"] != digest(Path(__file__).with_name("predict_serial_plain.py"))
        or proof["heads"] != ctrl["training"]
        or meta["source"] != ctrl["model"]
        or old["refs"] != digest(refs)
        or old["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or old["transfer"] != digest(Path("sewable/eval/sewability.py"))
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in meta["helpers"].items()
        )
        or proof["source"] != digest(pred / "sealed.json")
        or proof["rules"] != digest(pred / "rules.json")
        or set(meta["files"]) != {"draw.json", "paths.json"}
        or any(digest(pred / k) != v for k, v in meta["files"].items())
    ):
        raise ValueError("Unpaired sources")
    _, n = read_inputs("serial", serial, grade, False)
    train, keys = inventory(paired, meta["pilot"])
    cases = cohort(paired, refs)[:n]
    proposals = list(
        zip(read(pred / "draw.json"), read(pred / "rules.json"), strict=True)
    )
    unseen = [
        int(contour_key(*structure(json.loads(c["geometry_text"]))) not in keys)
        for c in cases
    ]
    if (
        len(proposals) != n
        or len({c["design_id"] for c in cases} - train) != n
        or (n == 500 and sum(unseen) != 111)
    ):
        raise ValueError("Mismatched cohort")
    return cases, keys, proposals, unseen


def summarize(rows):
    if [r["rank"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Broken denominator")
    summary = []
    contrasts = []
    for support in ("total", "seen", "unseen"):
        group = [
            r
            for r in rows
            if support == "total" or r["unseen"] == int(support == "unseen")
        ]
        n = len(group)
        if not n:
            continue
        for arm in ARMS:
            for method in METHODS:
                t = {k: sum(r[arm][method][k] for r in group) for k in KEYS}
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
                    raise ValueError("Dropped outcomes")
                t["cd_um"] = round(t["cd_um"] / t["valid"]) if t["valid"] else ""
                for k in ("f1_ppm", "iou_ppm"):
                    t[k] = round(t[k] / n)
                summary.append(dict(support=support, n=n, arm=arm, method=method, **t))
        for a, m, b, v in DIFFS:
            delta = np.array(
                [
                    [
                        (r[a][m][k] - r[b][v][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in EFFECTS
                    ]
                    for r in group
                ]
            )
            for k, col, (avg, lo, hi) in zip(
                EFFECTS, delta.T, interval(delta), strict=True
            ):
                contrasts.append(
                    {
                        "support": support,
                        "n": n,
                        "arm": a,
                        "method": m,
                        "control": b,
                        "baseline": v,
                        "metric": k,
                        "higher": int((col > 0).sum()),
                        "lower": int((col < 0).sum()),
                        "tied": int((col == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return summary, contrasts


def run(paired, refs, serial, grade, pred, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, keys, pairs, unseen = sources(paired, refs, serial, grade, pred)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "control": digest(grade / "protocol.json"),
            "source": digest(pred / "done.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "score_anonymous",
                    "score_incidence_rules",
                    "replay_t2_sources",
                    "rematch_coupled_images",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                    "score_coupled_images",
                    "stitch_topology",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    results = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        name = f"case_{i:03d}.json"
        ctrl = read(grade / name)
        if ctrl["rank"] != i or ctrl["unseen"] != unseen[i - 1]:
            raise ValueError("Wrong control")
        if not (out / name).exists():
            d, r = pairs[i - 1]
            stats, paths = score(i, d, r, c, keys)
            row = {
                "rank": i,
                "unseen": unseen[i - 1],
                "source": digest(grade / name),
                "plain": stats,
                "paths": paths,
            }
            record_json(out / name, json.loads(compact(row)))
        saved = read(out / name)
        if (
            saved["source"] != digest(grade / name)
            or saved["rank"] != i
            or saved["unseen"] != ctrl["unseen"]
        ):
            raise ValueError("Resume mismatch")
        saved.pop("paths")
        results.append({**saved, **ctrl["legal"]})
        if i % 10 == 0:
            print(i, flush=True)
    a, b = summarize(results)
    d = out / ("first" if first else "all")
    d.mkdir()
    write(d / "summary.csv", a)
    write(d / "contrasts.csv", b)
    print("complete", len(results), len(a), len(b), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "pred", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
