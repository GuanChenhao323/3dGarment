"""Separate effects of geometry projection, declared operations and simultaneous repair."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_bounded_gathers import sign_flip
from predict_stitch_program import digest, read, record_json
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

ARMS = ("raw", "equal", "median", "equal_count", "median_count", "posterior")
PAIRS = tuple((k, "raw") for k in ARMS[1:]) + (
    ("median", "equal"),
    ("median_count", "equal_count"),
    ("posterior", "equal_count"),
    ("posterior", "median_count"),
    ("median_count", "median"),
    ("posterior", "median"),
    ("equal_count", "equal"),
)
BINARY = ("t2", "strict", "verified", "exact_verified")
FIELDS = (*BINARY, "over", "iou_ppm", "f1_ppm")


def paired(rows, a, b, tag):
    stats = []
    z = np.array(
        [
            [(r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1) for k in FIELDS]
            for r in rows
        ]
    )
    for key, delta, ci in zip(FIELDS, z.T, interval(z), strict=True):
        record = effect(tag, a, b, key, delta, ci)
        if key in BINARY:
            scores = defaultdict(int)
            for x, value in zip(rows, delta, strict=True):
                scores[x["cluster"]] += int(value)
            vals = list(scores.values())
            record.update(
                clusters=len(vals),
                positive=sum(v > 0 for v in vals),
                negative=sum(v < 0 for v in vals),
                largest=max(0, max(vals)),
                without_largest=sum(vals) - max(0, max(vals)),
                cluster_p_ppm=round(1e6 * sign_flip(vals)),
            )
        else:
            record.update(
                dict.fromkeys(
                    (
                        "clusters",
                        "positive",
                        "negative",
                        "largest",
                        "without_largest",
                        "cluster_p_ppm",
                    ),
                    "",
                )
            )
        stats.append(record)
    return stats


def tables(rows):
    summary = []
    effects = []
    for tag, g in groups(rows):
        for m in ARMS:
            valid = sum(r[m]["valid"] for r in g)
            met = {
                k: sum(r[m][k] for r in g)
                for k in (
                    *FIELDS,
                    "matched",
                    "complete",
                    "post_complete",
                    "lost",
                    "reassigned",
                    "t1_fail",
                    "fixed",
                    "harmed",
                )
            }
            for k in ("iou_ppm", "f1_ppm"):
                met[k] = round(met[k] / len(g))
            cd = round(sum(r[m]["cd_um"] for r in g) / valid) if valid else ""
            summary.append(
                dict(support=tag, method=m, n=len(g), valid=valid, cd_um=cd, **met)
            )
        for a, b in PAIRS:
            effects.extend(paired(g, a, b, tag))
    return summary, effects


def combine(raw, s, group):
    v = raw["plain"]["raw"]
    v = dict(
        v,
        verified=v["stable_cut"] * v["t2"],
        exact_verified=v["stable_cut"] * v["t2"] * v["exact"],
    )
    if raw["unseen"] != s["unseen"] or raw["rank"] != s["rank"]:
        raise ValueError("Case mismatch")
    row = {"rank": raw["rank"], "cluster": group, "unseen": s["unseen"], "raw": v}
    for k in ARMS[1:]:
        t = s[k]
        if (
            any(
                t[key] != v[key]
                for key in ("matched", "complete", "valid", "generation_rejected")
            )
            or t["over"] != v["over"] - t["fixed"] + t["harmed"]
            or t["verified"] != t["t2"] * t["stable_cut"]
            or t["exact_verified"] != v["exact"] * t["verified"]
        ):
            raise ValueError("Changed generation base")
        row[k] = t
    return row


def run(paired, refs, base, archive, grade0, out, first):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    marker = grade0 / ("first" if first else "all") / "done.json"
    cfg = read(grade0 / "protocol.json")
    proof = read(marker)
    seal = read(archive / "solve/all/done.json")
    if (
        proof["source"] != digest(grade0 / "protocol.json")
        or cfg["code"]
        != digest(Path(__file__).with_name("score_protected_projection.py"))
        or cfg["archive"] != digest(archive / "solve/all/done.json")
        or seal["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(base / "protocol.json")["refs"] != digest(refs)
    ):
        raise ValueError("Changed input")
    cases = cohort(paired, refs)
    rows = []
    for i in range(8 if first else 500):
        name = f"case_{i+1:03d}.json"
        a, b, c = base / name, archive / "solve" / name, grade0 / name
        if (
            digest(c) != proof["files"][name]
            or digest(b) != seal["files"][name]
            or read(b)["source"][0] != digest(a)
        ):
            raise ValueError("Changed record")
        key = contour_key(*structure(json.loads(cases[i]["geometry_text"])))
        rows.append(combine(read(a), read(c), key))
    s, t = tables(rows)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(marker),
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_joint_runs",
                    "audit_bounded_gathers",
                    "stitch_topology",
                    "summarize_visual_mates",
                )
            ),
            "n": len(rows),
        },
    )
    write(out / "summary.csv", s)
    write(out / "contrasts.csv", t)
    print("complete", len(rows), len(s), len(t), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "archive", "grade0", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
