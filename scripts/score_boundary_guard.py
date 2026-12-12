"""Grade sealed boundary corrections using reference rules and post-edit correspondence."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_boundary_lengths import archive_data, dependencies, errors, failed
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import assess, grade, mapping_of
from score_joint_runs import effect
from seam_fragments import signature
from solve_boundary_guard import BASE, POLICIES, STAGES
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

MODES = ("original", *POLICIES)
MEASURES = (*STAGES, "joint", "retained", "verified", "t2", "iou_ppm", "f1_ppm")


def outcomes(values, score, previous=None):
    bad = {k: failed(values[k]) for k in STAGES}
    joint = set.union(*bad.values())
    if len(bad["analytic"]) != score["over"] or any(
        len(values[k]) != score["matched"] for k in STAGES
    ):
        raise ValueError("Wrong analytic matches")
    if previous is None:
        previous = joint
    counts = {k: len(v) for k, v in bad.items()}
    counts.update(
        joint=len(joint),
        retained=int(bool(score["verified"]) and not joint),
        fixed=len(previous - joint),
        harmed=len(joint - previous),
    )
    counts.update(
        {
            k: score[k]
            for k in (
                "verified",
                "t2",
                "valid",
                "matched",
                "iou_ppm",
                "f1_ppm",
                "cd_um",
                "t1_fail",
            )
        }
    )
    return counts, sorted(joint)


def evaluate(source, raw, baseline, proposal, case):
    score, truth, arms = source
    if not score["rank"] == raw["rank"] == baseline["rank"] == proposal["rank"]:
        raise ValueError("Wrong design")
    row = {"rank": score["rank"], "unseen": score["unseen"], "data": {}, "proof": {}}
    if bool(arms) != bool(proposal["arms"]) or bool(arms) != bool(baseline["errors"]):
        raise ValueError("Missing proposal")
    ctx = None
    cache = {}
    if arms:
        p = arms["raw"][0]
        tr = raw["paths"]["trace"]
    for m in BASE:
        v = baseline["errors"][m] if arms else {k: [] for k in STAGES}
        start, before = outcomes(v, score[m])
        row["data"][m] = {
            "original": {
                "stats": start,
                "bad": before,
                "status": "original",
                "motion_um": 0,
            }
        }
        for mode in POLICIES:
            item = (
                proposal["arms"][m][mode]
                if arms
                else {"step": None, "status": "failed"}
            )
            if bool(item["step"]) != (item["status"] == "changed"):
                raise ValueError("Mismatched fallback")
            if item["step"] is None:
                row["data"][m][mode] = {
                    "stats": start,
                    "bad": before,
                    "status": item["status"],
                    "motion_um": 0,
                }
                continue
            if ctx is None:
                ctx = mapping_of(p, case, tr)
                initial = failures(p)
            key = compact(item["step"])
            if key not in cache:
                stats, q = assess(
                    p,
                    {"step": item["step"], "status": "ok"},
                    tr,
                    raw["plain"]["raw"],
                    initial,
                )
                post, proof = grade(q, ctx, tr, stats)
                stats.update(post)
                cache[key] = (q, stats)
                row["proof"][m + "_" + mode] = proof
            q, stats = cache[key]
            sizes = {
                k: {(n, i): x for n, i, x in vec} for k, vec in item["lengths"].items()
            }
            measured = {
                (n, i): float(e.length())
                for n, panel in q.panels.items()
                for i, e in enumerate(panel.edges)
            }
            if (
                any(set(lines) != set(measured) for lines in sizes.values())
                or max(abs(sizes["analytic"][k] - x) for k, x in measured.items())
                > 1e-6
            ):
                raise ValueError("Changed edge lengths")
            final = {k: errors(sizes[k], truth) for k in STAGES}
            result, bad = outcomes(final, stats, set(before))
            row["data"][m][mode] = {
                "stats": result,
                "bad": bad,
                "status": item["status"],
                "motion_um": item["motion_um"],
            }
    return row


def tables(rows):
    summary = []
    contrasts = []
    for tag, g in groups(rows):
        for m in BASE:
            arms = {mode: [r["data"][m][mode] for r in g] for mode in MODES}
            for mode, items in arms.items():
                totals = {
                    k: sum(v["stats"][k] for v in items) for k in items[0]["stats"]
                }
                for k in ("iou_ppm", "f1_ppm"):
                    totals[k] = round(totals[k] / len(g))
                totals["cd_um"] = (
                    round(totals["cd_um"] / totals["valid"]) if totals["valid"] else ""
                )
                flags = {
                    k: sum(v["status"] == k for v in items)
                    for k in (
                        "stable",
                        "changed",
                        "limit",
                        "cut",
                        "lost",
                        "unchanged",
                        "failed",
                    )
                }
                summary.append(
                    dict(
                        support=tag,
                        method=m,
                        mode=mode,
                        n=len(g),
                        **totals,
                        **flags,
                        max_um=max(v["motion_um"] for v in items),
                        mean_um=round(np.mean([v["motion_um"] for v in items])),
                    )
                )
            for a, b in (
                ("fixed", "original"),
                ("scaled", "original"),
                ("scaled", "fixed"),
            ):
                z = np.array(
                    [
                        [
                            (v["stats"][k] - w["stats"][k])
                            / (1e6 if k.endswith("_ppm") else 1)
                            for k in MEASURES
                        ]
                        for v, w in zip(arms[a], arms[b], strict=True)
                    ]
                )
                for k, x, ci in zip(MEASURES, z.T, interval(z), strict=True):
                    contrasts.append(dict(arm=m, **effect(tag, a, b, k, x, ci)))
    return summary, contrasts


def run(
    paired_dir,
    refs,
    pred,
    rules,
    base,
    archive,
    draw,
    solutions,
    grade0,
    boundary,
    guard,
    out,
    first,
):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    load = archive_data(pred, rules, base, archive, draw, solutions, grade0)
    part = "first" if first else "all"
    marker = guard / ("first.json" if first else "done.json")
    cfg = read(guard / "protocol.json")
    proof = read(marker)
    bl = read(boundary / "protocol.json")
    checked = read(boundary / part / "done.json")
    if (
        cfg["source"] != digest(solutions / "done.json")
        or proof["source"] != digest(guard / "protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("solve_boundary_guard.py"))
        or bl["code"] != cfg["sampling"]
        or cfg["sampling"]
        != digest(Path(__file__).with_name("audit_boundary_lengths.py"))
        or any(bl[k] != v or cfg[k] != v for k, v in dependencies().items())
        or checked["source"] != digest(boundary / "protocol.json")
        or bl["source"] != digest(grade0 / "all/done.json")
        or read(pred / "sealed.json")["paired"] != digest(paired_dir / "paired.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
    ):
        raise ValueError("Different study inputs")
    cases = cohort(paired_dir, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "guard": proof["source"],
            "baseline": checked["source"],
            "helpers": signature(
                (
                    "run_free_boundary",
                    "score_joint_runs",
                    "score_coupled_images",
                    "rematch_coupled_images",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        sha = digest(guard / name)
        original = digest(boundary / name)
        if sha != proof["files"][name] or original != checked["files"][name]:
            raise ValueError("Unsealed case")
        dest = out / name
        if not dest.exists():
            row = evaluate(
                load(i),
                read(base / name),
                read(boundary / name),
                read(guard / name),
                cases[i - 1],
            )
            record_json(
                dest,
                json.loads(
                    compact(dict(**row, source=stamp, guard=sha, baseline=original))
                ),
            )
        row = read(dest)
        if (
            row["rank"] != i
            or row["source"] != stamp
            or row["guard"] != sha
            or row["baseline"] != original
        ):
            raise ValueError("Wrong score")
        files[name] = digest(dest)
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    summary, contrasts = tables(rows)
    write(folder / "summary.csv", summary)
    write(folder / "contrasts.csv", contrasts)
    record_json(
        folder / "done.json",
        {"source": stamp, "files": files, "manifest": digest(marker)},
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired_dir",
        "refs",
        "pred",
        "rules",
        "base",
        "archive",
        "draw",
        "solutions",
        "grade0",
        "boundary",
        "guard",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
