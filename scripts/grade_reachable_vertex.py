"""Evaluate reachable-vertex training against the original geometry with fixed stitch addresses."""

import argparse
import json
from pathlib import Path

import numpy as np
from draw_port_stream import checked
from grade_port_stream import FIELDS, check, score_archive
from grade_stitch_vertex import as_trace, sealed
from guard_cut_geometry import failures
from predict_reachable_vertex import sources
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from score_stitch_vertex import compare
from score_stitch_vertex import grade as original
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write
from train_reachable_vertex import MODES

from sewable.gen.stitch_program import compact

ALL = ("paired", *MODES)
RAW = ("valid", "complete", "cut_fail", "matched", "over", "iou_ppm", "f1_ppm")
PAIRS = [(m, "paired") for m in MODES] + [
    ("program", "measured"),
    ("program", "direct"),
]
KEYS = (
    "fixed_raw",
    "fixed_after",
    "complete",
    "t2",
    "verified",
    "exact_verified",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def evaluate(i, r, c, a, b):
    if not r["rank"] == a["rank"] == b["rank"] == i or a["unseen"] != b["unseen"]:
        raise ValueError("Wrong case")
    tr = a["trace"]["paired"]
    baseline = b["paired"]["program"]
    row = {"rank": i, "unseen": a["unseen"], "proof": {}}
    row["paired"] = {
        "raw": {k: a["paired"][k] for k in RAW},
        "fixed_raw": a["paired"]["over"],
        "fixed_after": baseline["over"],
        **{k: baseline[k] for k in FIELDS},
    }
    truth = reference(c)
    target = contour_key(*structure(json.loads(c["geometry_text"])))
    for m in MODES:
        d = r[m]["drawing"]
        ev = r[m]["solution"]
        base, trace, p = original(d, *truth, tr)
        detail = None
        if p is None:
            if ev["status"] != "generation_rejected":
                raise ValueError("Missing rejection")
            v = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
            exact = False
            fixed = 0
        else:
            exact = int(contour_key(*structure(d["geometry"])) == target)
            oracle = as_trace(trace)
            v, q = assess(p, ev, oracle, base, failures(p))
            v.update(dict.fromkeys(FINAL, 0))
            fixed = 0
            if v["valid"]:
                fixed = len(compare(q, tr["ops"]))
                scores, detail = grade(q, mapping_of(p, c, oracle), oracle, v)
                v.update(scores, exact_verified=exact * scores["verified"])
        check(v, base, exact)
        row[m] = {
            "raw": {k: base[k] for k in RAW},
            "fixed_raw": base["fixed_over"],
            "fixed_after": fixed,
            **v,
        }
        row["proof"][m] = {"initial": trace, "final": detail}
    return row


def summarize(rows):
    tables = []
    contrasts = []
    for tag, g in groups(rows):
        common = [r for r in g if all(r[m]["valid"] for m in ALL)]
        for m in ALL:
            v = {k: sum(r[m][k] for r in g) for k in FIELDS}
            raw = {k: sum(r[m]["raw"][k] for r in g) for k in RAW}
            for z in (v, raw):
                for k in ("iou_ppm", "f1_ppm"):
                    z[k] = round(z[k] / len(g))
            v["cd_um"] = round(v["cd_um"] / v["valid"]) if v["valid"] else ""
            tables.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    "common": len(common),
                    "addresses": sum(r["paired"]["matched"] for r in common),
                    **{k: sum(r[m][k] for r in common) for k in KEYS[:2]},
                    **{"raw_" + k: w for k, w in raw.items()},
                    **v,
                }
            )
        for u, w in PAIRS:
            for h, metrics in ((common, KEYS[:2]), (g, KEYS[2:])):
                if not h:
                    continue
                delta = np.array(
                    [
                        [
                            (r[u][k] - r[w][k]) / (1e6 if k.endswith("_ppm") else 1)
                            for k in metrics
                        ]
                        for r in h
                    ]
                )
                for k, z, ci in zip(metrics, delta.T, interval(delta), strict=True):
                    contrasts.append(effect(tag, u, w, k, z, ci))
    return tables, contrasts


def run(paired, refs, pred, old, raw, prior, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    cfg = read(pred / "protocol.json")
    files = sealed(pred, part)
    ctrl, rf = score_archive(raw, "score_stitch_vertex")
    full, bf = score_archive(prior, "grade_stitch_vertex")
    if (
        len(files) != n
        or cfg["small"]
        or cfg["code"]
        != digest(Path(__file__).with_name("predict_reachable_vertex.py"))
        or cfg["helpers"] != sources()
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["vertex"] != digest(old / "all/done.json")
        or ctrl["input"] != digest(old / "protocol.json")
        or ctrl["refs"] != digest(refs)
        or not full["full"]
        or full["raw"] != digest(raw / "protocol.json")
        or any(digest(Path("sewable/eval") / k) != v for k, v in ctrl["checks"].items())
    ):
        raise ValueError("Unpaired baseline")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "run_free_boundary",
                    "score_stitch_vertex",
                    "grade_stitch_vertex",
                    "score_joint_runs",
                    "score_coupled_images",
                    "rematch_coupled_images",
                    "guard_cut_geometry",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
            "input": digest(pred / "protocol.json"),
            "raw": digest(raw / "all/done.json"),
            "baseline": digest(prior / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    result = {}
    for i, c in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        r = checked(pred, files, i)
        a = checked(raw, rf, i)
        b = checked(prior, bf, i)
        if b["raw"] != rf[name] or r["vertex"] != a["prediction"]:
            raise ValueError("Wrong control")
        path = out / name
        if not path.exists():
            record_json(
                path,
                json.loads(
                    compact(
                        {
                            "source": stamp,
                            "input": files[name],
                            **evaluate(i, r, c, a, b),
                        }
                    )
                ),
            )
        row = read(path)
        if row["source"] != stamp or row["input"] != files[name] or row["rank"] != i:
            raise ValueError("Changed case")
        del row["proof"]
        rows.append(row)
        result[name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    for key, table in zip(
        ("summary.csv", "contrasts.csv"), summarize(rows), strict=True
    ):
        write(folder / key, table)
        result[part + "/" + key] = digest(folder / key)
    record_json(folder / "done.json", {"source": stamp, "files": result})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "old", "raw", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
