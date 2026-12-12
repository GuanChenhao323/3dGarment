"""Privileged gather substitutions on the same generated pairs and original movement budget."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_boundary_lengths import archive_data, dependencies
from audit_protected_baselines import combine, paired
from compare_visible_repairs import pair
from free_pair_readout import project
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from protected_projection import refine
from run_free_boundary import assess, grade, mapping_of
from score_gather_distribution import TYPES, contrast
from score_modal_gather import split
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact

POLICIES = ("amount", "declared")
BASE = "median_count"


def replace(ops, truth, mode):
    if mode not in POLICIES:
        raise ValueError("Unknown intervention")
    by_key = {pair(*t[1:3]): t for t in truth}
    keys = [pair(*t[1:3]) for t in ops]
    if (
        len(keys) != len(set(keys))
        or len(truth) != len(by_key)
        or not set(by_key) <= set(keys)
    ):
        raise ValueError("Ambiguous or missing match")
    out = []
    for t, k in zip(ops, keys, strict=True):
        r = by_key.get(k)
        if r is None:
            out.append(t)
            continue
        if r[0] not in ("gather", "ease", "seam_equal"):
            raise ValueError("Unexpected declaration")
        if r[0] == "gather":
            same = t[0] == "gather" and tuple(t[1]) == tuple(r[1])
            out.append(r if same or mode == "declared" else t)
        elif mode == "declared" and t[0] == "gather":
            out.append(["seam_equal", list(k[0]), list(k[1])])
        else:
            out.append(t)
    return out


def correction(p, ops):
    # Point masses are used only to record diagnostics. The solver counts passes.
    grid = sorted({float(t[3]) for t in ops if t[0] == "gather"})
    prob = {
        i: (np.asarray(grid) == t[3]).astype(float)
        for i, t in enumerate(ops)
        if t[0] == "gather"
    }
    anchor = project({"oracle": ops}, p)["oracle"]
    if anchor["status"] != "ok":
        return {"status": "failed", "anchor": anchor}
    result = refine(p, ops, anchor, prob, grid, False)
    return {"status": "solved", "anchor": anchor, "better": result}


def evaluate(loaded, raw, case):
    s, truth, arms = loaded
    if split(truth) != s["labels"]:
        raise ValueError("Unpaired labels")
    row = combine(raw, s, None)
    row.update(labels=s["labels"], bad={BASE: s["bad"][BASE]}, proposals={}, checks={})
    cache = {}
    ctx = None
    for m in POLICIES:
        row[m] = row[BASE]
        row["bad"][m] = row["bad"][BASE]
        if not arms:
            row["proposals"][m] = {"status": "rejected", "changed": 0}
            continue
        p = arms["raw"][0]
        initial = arms[BASE][1]
        ops = replace(initial, truth, m)
        changed = sum(
            compact(a) != compact(b) for a, b in zip(initial, ops, strict=True)
        )
        if not changed:
            row["proposals"][m] = {"status": "same", "changed": 0}
            continue
        key = compact(ops)
        if key not in cache:
            proposal = correction(p, ops)
            if proposal["status"] == "failed":
                cache[key] = (proposal, row[BASE], row["bad"][BASE], None)
            else:
                tr = raw["paths"]["trace"]
                if ctx is None:
                    ctx = mapping_of(p, case, tr)
                step = proposal["better"]["step"] or proposal["anchor"]["step"]
                stats, q = assess(
                    p,
                    {"status": "ok", "step": step},
                    tr,
                    raw["plain"]["raw"],
                    failures(p),
                )
                post, proof = grade(q, ctx, tr, stats)
                stats.update(post)
                stats["exact_verified"] = stats["verified"] * row["raw"]["exact"]
                bad = [i for i, t in enumerate(truth) if residual(q, t) > 3]
                if len(bad) != stats["over"]:
                    raise ValueError("Changed count")
                cache[key] = (proposal, stats, bad, proof)
        pr, row[m], row["bad"][m], row["checks"][m] = cache[key]
        row["proposals"][m] = dict(pr, changed=changed)
    return row


def tables(rows):
    summary, comparisons, seams = [], [], []
    for tag, g in groups(rows):
        for m in (BASE, *POLICIES):
            data = {
                k: sum(r[m][k] for r in g)
                for k in (
                    "valid",
                    "over",
                    "t2",
                    "strict",
                    "verified",
                    "exact_verified",
                    "matched",
                    "fixed",
                    "harmed",
                    "t1_fail",
                    "lost",
                    "reassigned",
                )
            }
            for k in ("iou_ppm", "f1_ppm"):
                data[k] = round(sum(r[m][k] for r in g) / len(g))
            data["cd_um"] = (
                round(sum(r[m]["cd_um"] for r in g) / data["valid"])
                if data["valid"]
                else ""
            )
            attempts = [r["proposals"][m] for r in g] if m != BASE else []
            summary.append(
                dict(
                    support=tag,
                    method=m,
                    n=len(g),
                    changes=sum(v["changed"] for v in attempts),
                    designs=sum(v["changed"] > 0 for v in attempts),
                    failed=sum(v["status"] == "failed" for v in attempts),
                    limited=sum(
                        v.get("better", {}).get("status") == "limit" for v in attempts
                    ),
                    **data,
                )
            )
        for a, b in (("amount", BASE), ("declared", BASE), ("declared", "amount")):
            comparisons.extend(paired(g, a, b, tag))
            seams.extend(dict(support=tag, **contrast(g, k, a, b)) for k in TYPES)
    return {"summary": summary, "contrasts": comparisons, "seams": seams}


def run(
    paired_dir, refs, pred, rules, base, archive, draw, solutions, grade0, out, first
):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    get = archive_data(pred, rules, base, archive, draw, solutions, grade0)
    if (
        read(pred / "sealed.json")["paired"] != digest(paired_dir / "paired.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(base / "protocol.json")["refs"] != digest(refs)
    ):
        raise ValueError("Different cohort")
    cases = cohort(paired_dir, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(grade0 / "all/done.json"),
            "code": digest(Path(__file__)),
            "privileged": True,
            "extra": signature(
                (
                    "audit_boundary_lengths",
                    "audit_protected_baselines",
                    "free_pair_readout",
                    "protected_projection",
                    "run_free_boundary",
                    "score_gather_distribution",
                )
            ),
            **dependencies(),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        loaded = get(i + 1)
        if not (out / name).exists():
            row = evaluate(loaded, read(base / name), cases[i])
            record_json(out / name, json.loads(compact(dict(**row, source=stamp))))
        row = read(out / name)
        if (
            row["source"] != stamp
            or row["rank"] != i + 1
            or row[BASE]["over"] != loaded[0][BASE]["over"]
        ):
            raise ValueError("Stale result")
        row["cluster"] = contour_key(*structure(json.loads(cases[i]["geometry_text"])))
        rows.append(row)
        files[name] = digest(out / name)
        if (i + 1) % 25 == 0:
            print(i + 1, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    for k, t in tables(rows).items():
        write(folder / (k + ".csv"), t)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("graded", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for (
        k
    ) in ["paired_dir", "refs", "pred", "rules", "base", "archive", "draw", "solutions", "grade0", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
