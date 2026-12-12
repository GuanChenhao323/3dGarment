"""Compare measured and program direct supervision on fixed generated paths."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_vertex_control import ARMS, signatures
from draw_port_stream import archive, checked
from grade_port_stream import FIELDS, METRICS, RAW, evaluate, score_archive
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from run_free_boundary import KEYS
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_shared_lengths import groups
from solve_stitch_vertex import RULES
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

CONTRASTS = (
    [(*ARMS, k, k) for k in RULES]
    + [(m, m, "program", k) for m in ARMS for k in ("equal", "measured")]
    + [(*ARMS, "program", "measured")]
)


def aggregate(rows, fields):
    v = {k: sum(r[k] for r in rows) for k in fields}
    for k in ("iou_ppm", "f1_ppm"):
        v[k] = round(v[k] / len(rows))
    if "cd_um" in fields:
        if sum(v[k] for k in KEYS[:4]) != len(rows):
            raise ValueError("Dropped design")
        v["cd_um"] = round(v["cd_um"] / v["valid"]) if v["valid"] else ""
    return v


def summarize(rows):
    table, tests = [], []
    for tag, g in groups(rows):
        for m in ARMS:
            raw = aggregate([r[m]["raw"] for r in g], RAW)
            for k in RULES:
                counts = aggregate([r[m][k] for r in g], FIELDS)
                table.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "rule": k,
                        **{"raw_" + a: b for a, b in raw.items()},
                        **counts,
                    }
                )
        for m, n, a, b in CONTRASTS:
            delta = np.array(
                [
                    [
                        (r[m][a][k] - r[n][b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, z, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                tests.append({"rule": a, "base_rule": b, **effect(tag, m, n, k, z, ci)})
    return table, tests


def compare(item, previous, ref):
    old = previous["direct"]
    d = old["drawing"]
    if (
        item["direct"]["drawing"] != d
        or item["direct"]["solutions"]["program"] != old["solution"]
    ):
        raise ValueError("Changed replay")
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    row = {"proof": {}}
    for m in ARMS:
        q = item[m]["drawing"]
        if q["status"] != d["status"] or (
            q["status"] == "ok" and structure(q["geometry"]) != structure(d["geometry"])
        ):
            raise ValueError("Changed generated path")
        exact = int(
            q["status"] == "ok" and contour_key(*structure(q["geometry"])) == target
        )
        row[m], row["proof"][m] = evaluate(ref, target, truth, item[m], exact)
    return row


def run(paired, refs, pred, prev, raw, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    cfg = read(pred / "protocol.json")
    files = sealed(pred, part)
    previous, pf = archive(prev, "predict_reachable_vertex")
    baseline, rf = score_archive(raw, "score_stitch_vertex")
    if (
        len(files) != n
        or cfg["code"] != digest(Path(__file__).with_name("direct_vertex_control.py"))
        or cfg["sources"] != signatures()
        or cfg["prev"] != digest(prev / "all/done.json")
        or previous["small"]
        or cfg["paired"] != digest(paired / "paired.json")
        or previous["paired"] != cfg["paired"]
        or baseline["refs"] != digest(refs)
        or any(
            digest(Path("sewable/eval") / k) != v for k, v in baseline["checks"].items()
        )
    ):
        raise ValueError("Changed source")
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
                    "stitch_topology",
                    "score_stitch_program",
                )
            ),
            "input": digest(pred / "protocol.json"),
            "raw": digest(raw / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    result = {}
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        item = checked(pred, files, i)
        old = checked(prev, pf, i)
        base = checked(raw, rf, i)
        if item["previous"] != pf[name] or old["vertex"] != base["prediction"]:
            raise ValueError("Wrong order")
        path = out / name
        if not path.exists():
            record_json(
                path,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "unseen": base["unseen"],
                            "source": stamp,
                            "input": files[name],
                            **compare(item, old, ref),
                        }
                    )
                ),
            )
        row = read(path)
        if (
            row["source"] != stamp
            or row["input"] != files[name]
            or row["rank"] != i
            or row["unseen"] != base["unseen"]
        ):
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
    for k in ("paired", "refs", "pred", "prev", "raw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
