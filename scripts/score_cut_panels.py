"""Independent scoring of sealed cut decisions at the original paired drawing's addresses."""

import argparse
import json
from pathlib import Path

import numpy as np
from choose_cut_panels import CHOICES, proposal, splice
from grade_stitch_vertex import RULES, as_trace, sealed
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import grade, mapping_of
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

RESULTS = (
    "t1_fail",
    "over",
    "t2",
    "verified",
    "exact_verified",
    "post_complete",
    "iou_ppm",
    "f1_ppm",
    "lost",
    "reassigned",
)
DIFFS = ("t1_fail", "over", "t2", "verified", "iou_ppm", "f1_ppm", "post_complete")


def changed(p, q, ctx, tr, exact, complete):
    if failures(q):
        raise ValueError("Incorrect cut decision")
    bad = compare(q, tr["oracle"])
    v = {
        "matched": len(tr["oracle"]),
        "complete": complete,
        "t1_fail": 0,
        "over": len(bad),
        "cut_directed": int(complete and not bad),
    }
    metrics, proof = grade(q, ctx, tr, v)
    v.update(metrics)
    v["exact_verified"] = exact * v["verified"]
    return {k: v[k] for k in RESULTS}, proof, bad, int(displacement(p, q) > 10.00001)


def check(v, base, choice):
    if (
        v["verified"] < base["verified"]
        or v["t1_fail"] != base["t1_fail"] - v["switch"]
    ):
        raise ValueError("Changed clean drawing or lost verification")
    if v["over"] != base["over"] - v["repaired"] + v["harmed"]:
        raise ValueError("Inconsistent anchor")
    if choice in ("bounded", "closure") and v["pred_loss"]:
        raise ValueError("Broken guard")
    if choice == "bounded" and v["vertex_outside"]:
        raise ValueError("Exceeded paired budget")


def evaluate(ref, d, a, b, dec, raw, old, local):
    if (
        len({r["rank"] for r in (d, a, b, dec, raw, old, local)}) != 1
        or not raw["unseen"] == old["unseen"] == local["unseen"]
    ):
        raise ValueError("Wrong cohort")
    row = {"rank": d["rank"], "unseen": old["unseen"], "proof": {}, "reason": {}}
    exact = int(
        contour_key(*structure(d["paired"]["geometry"]))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    tr = as_trace(raw["trace"]["paired"])
    ctx = None
    cache = {}
    for k in RULES:
        choices = dec["choices"][k]
        original = old["paired"][k]
        base = {key: original[key] for key in RESULTS}
        if (
            int(bool(choices["failures"])) != base["t1_fail"]
            or int(bool(choices["local_failures"])) != local["local"][k]["t1_fail"]
        ):
            raise ValueError("Cut replay changed")
        row["reason"][k] = {
            "failed": choices["failures"],
            "also_local": int(bool(choices["local_failures"])),
            "overlap": int(
                bool(set(choices["failed_panels"]) & set(choices["blocked_panels"]))
            ),
            "complete": original["complete"],
            "directed": original["directed"],
        }
        row[k] = {}
        row["proof"][k] = {}
        replay = None
        for choice in CHOICES:
            pick = choices[choice]
            names = pick["names"]
            v = {
                **base,
                "switch": int(bool(names)),
                "panels": len(names),
                "pred_loss": pick["harmed"],
                "pred_gain": pick["repaired"],
                "pred_over": pick["predicted_over"],
                "harmed": 0,
                "repaired": 0,
                "vertex_outside": 0,
            }
            if names:
                left, right = a["paths"]["paired"][k], b["paths"][k]
                if replay is None:
                    p, x, y, ops = proposal(d, k, left, right)
                    if ctx is None:
                        ctx = mapping_of(p, ref, tr)
                    before = compare(x, tr["oracle"])
                    if len(before) != base["over"]:
                        raise ValueError("Wrong original violations")
                    replay = (p, x, y, ops, before)
                p, x, y, ops, before = replay
                mixed = splice(x, y, names)
                if len(compare(mixed, ops)) != pick["predicted_over"]:
                    raise ValueError("Different predicted passes")
                token = compact([left, right, names])
                if token not in cache:
                    cache[token] = changed(
                        p, mixed, ctx, tr, exact, original["complete"]
                    )
                result, proof, bad, outside = cache[token]
                v.update(result)
                v.update(
                    harmed=len(bad - before),
                    repaired=len(before - bad),
                    vertex_outside=outside,
                )
                row["proof"][k][choice] = {"rematch": proof, "bad": sorted(bad)}
                if choice == "whole" and any(
                    v[z] != local["local"][k][z]
                    for z in ("post_complete", "f1_ppm", "iou_ppm")
                ):
                    raise ValueError("Different local output")
            check(v, base, choice)
            row[k][choice] = v
    return row


def summarize(rows):
    table = []
    effects = []
    diag = []
    for tag, g in groups(rows):
        for k in RULES:
            for choice in CHOICES:
                totals = {z: sum(r[k][choice][z] for r in g) for z in g[0][k][choice]}
                for z in ("iou_ppm", "f1_ppm"):
                    totals[z] = round(totals[z] / len(g))
                table.append(
                    {"support": tag, "n": len(g), "rule": k, "method": choice, **totals}
                )
                if choice == "paired":
                    continue
                delta = np.array(
                    [
                        [
                            (r[k][choice][z] - r[k]["paired"][z])
                            / (1e6 if z.endswith("_ppm") else 1)
                            for z in DIFFS
                        ]
                        for r in g
                    ]
                )
                for key, z, ci in zip(DIFFS, delta.T, interval(delta), strict=True):
                    effects.append(
                        {"rule": k, **effect(tag, choice, "paired", key, z, ci)}
                    )
            for subset in ("all", "new", "both"):
                active = [
                    r["reason"][k]
                    for r in g
                    if r["reason"][k]["failed"]
                    and (
                        subset == "all"
                        or r["reason"][k]["also_local"] == int(subset == "both")
                    )
                ]
                for reason in (
                    "all",
                    *sorted({t for r in active for t in r["failed"]}),
                ):
                    v = [r for r in active if reason == "all" or reason in r["failed"]]
                    diag.append(
                        {
                            "support": tag,
                            "rule": k,
                            "subset": subset,
                            "reason": reason,
                            "n": len(v),
                            **{
                                z: sum(r[z] for r in v)
                                for z in ("overlap", "complete", "directed")
                            },
                        }
                    )
    return table, effects, diag


def run(pred, solve, local, decisions, paired, refs, raw, full, contrast, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    folders = (pred, solve, local, decisions, raw, full, contrast)
    hashes = [digest(f / "protocol.json") for f in folders]
    seals = [sealed(f, part) for f in folders]
    src = read(decisions / "protocol.json")
    if (
        hashes[:3] != src["sources"]
        or src["code"] != digest(Path(__file__).with_name("choose_cut_panels.py"))
        or src["helpers"] != signature(src["helpers"])
        or any(digest(Path("sewable/check") / k) != v for k, v in src["checks"].items())
        or read(pred / "protocol.json")["paired"] != digest(paired / "paired.json")
        or read(raw / "protocol.json")["refs"] != digest(refs)
        or read(full / "protocol.json")["raw"] != hashes[4]
        or read(contrast / "protocol.json")["partner"] != hashes[5]
    ):
        raise ValueError("Unpaired runs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "input": hashes,
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "choose_cut_panels",
                    "grade_stitch_vertex",
                    "rematch_local_vertex",
                    "run_free_boundary",
                    "score_stitch_vertex",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "solve_shared_lengths",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, c in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        signature_row = [digest(f / name) for f in folders]
        if signature_row != [z[name] for z in seals]:
            raise ValueError("Unsealed case")
        path = out / name
        if not path.exists():
            d, a, b, dec, r, old, ctrl = (read(f / name) for f in folders)
            if (
                dec["hashes"] != signature_row[:3]
                or old["raw"] != signature_row[4]
                or old["solved"] != signature_row[1]
                or ctrl["partner_source"] != signature_row[5]
            ):
                raise ValueError("Wrong case")
            row = evaluate(c, d, a, b, dec, r, old, ctrl)
            record_json(
                path,
                json.loads(compact({"source": stamp, "hashes": signature_row, **row})),
            )
        row = read(path)
        if row["source"] != stamp or row["rank"] != i or row["hashes"] != signature_row:
            raise ValueError("Changed case")
        files[name] = digest(path)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    tables = summarize(rows)
    for name, items in zip(("summary", "contrasts", "reasons"), tables, strict=True):
        file = folder / (name + ".csv")
        write(file, items)
        files[part + "/" + file.name] = digest(file)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(rows), [len(v) for v in tables], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "pred",
        "solve",
        "local",
        "decisions",
        "paired",
        "refs",
        "raw",
        "full",
        "contrast",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
