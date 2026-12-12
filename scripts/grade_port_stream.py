"""Independently rematch projected port-stream drawings, retaining every failed design."""

import argparse
import json
from pathlib import Path

import numpy as np
from draw_port_stream import ALL, archive, checked, code
from grade_stitch_vertex import as_trace, sealed
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, KEYS, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_port_stream import PAIRS
from score_stitch_program import reference
from score_stitch_vertex import grade as original
from seam_fragments import signature
from solve_shared_lengths import groups
from solve_stitch_vertex import RULES
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

FIELDS = tuple(dict.fromkeys(KEYS + FINAL))
RAW = ("valid", "complete", "matched", "over", "cut_fail", "clean", "iou_ppm", "f1_ppm")
METRICS = (
    "complete",
    "t2",
    "strict",
    "verified",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
    "t1_fail",
)
CONTRASTS = [(a, k, b, k) for a, b in PAIRS for k in RULES] + [
    (a, "program", a, k) for a in ALL for k in ("equal", "measured")
]


def check(v, base, exact):
    if (
        sum(v[k] for k in KEYS[:4]) != 1
        or not 0
        <= v["verified"]
        <= v["stable_cut"]
        <= v["cut_directed"]
        <= v["complete"]
        <= v["valid"]
        <= base["valid"]
        or v["exact_verified"] != exact * v["verified"]
        or v["strict"] != v["t2"] * v["complete"]
        or v["verified"] != v["t2"] * v["stable_cut"]
        or (
            v["valid"]
            and (
                v["over"] != base["over"] - v["fixed"] + v["harmed"]
                or v["matched"] != base["matched"]
                or v["complete"] != base["complete"]
            )
        )
    ):
        raise ValueError("Inconsistent reference accounting")


def raw(r):
    return {k: r[k] for k in RAW}


def evaluate(ref, target, truth, entry, exact):
    d = entry["drawing"]
    if d["status"] == "overflow":
        d = {"status": "limit"}
    base, tr, p = original(d, *truth, None)
    result = {"raw": raw(base)}
    proof = {"initial": tr}
    if p is not None:
        if int(contour_key(*structure(d["geometry"])) == target) != exact:
            raise ValueError("Different topology")
        tr = as_trace(tr)
        issues = failures(p)
    ctx = None
    cache = {}
    for k in RULES:
        ev = entry["solutions"][k]
        key = compact(ev)
        if key not in cache:
            if p is None:
                if ev["status"] != "generation_rejected":
                    raise ValueError("Solution without drawing")
                v = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
                detail = None
            else:
                v, q = assess(p, ev, tr, base, issues)
                v.update(dict.fromkeys(FINAL, 0))
                detail = None
                if v["valid"]:
                    if ctx is None:
                        ctx = mapping_of(p, ref, tr)
                    scores, detail = grade(q, ctx, tr, v)
                    v.update(scores, exact_verified=exact * scores["verified"])
            check(v, base, exact)
            cache[key] = (v, detail)
        result[k], proof[k] = cache[key]
    return result, proof


def summarize(rows):
    table, tests, initial = [], [], []

    def aggregate(seq, fields):
        counts = {k: sum(v[k] for v in seq) for k in fields}
        for k in ("iou_ppm", "f1_ppm"):
            counts[k] = round(counts[k] / len(seq))
        if "cd_um" in fields:
            counts["cd_um"] = (
                round(counts["cd_um"] / counts["valid"]) if counts["valid"] else ""
            )
        return counts

    for tag, g in groups(rows):
        for m in ALL:
            item = {"support": tag, "n": len(g), "method": m}
            initial.append({**item, **aggregate([r[m]["raw"] for r in g], RAW)})
            for k in RULES:
                z = aggregate([r[m][k] for r in g], FIELDS)
                if sum(z[c] for c in KEYS[:4]) != len(g):
                    raise ValueError("Dropped inputs")
                table.append({**item, "rule": k, **z})
        for m, a, n, b in CONTRASTS:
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
    return initial, table, tests


def score_archive(root, script):
    cfg = read(root / "protocol.json")
    files = sealed(root, "all")
    tables = {"all/summary.csv", "all/contrasts.csv"}
    expected = {f"case_{i:03d}.json" for i in range(1, 501)}
    if (
        cfg["code"] != digest(Path(__file__).with_name(script + ".py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or set(files) != expected | tables
        or any(digest(root / k) != files[k] for k in tables)
    ):
        raise ValueError("Stale scores")
    return cfg, files


def run(paired, refs, draw, topology, prior, solved, old, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    pred = read(draw / "protocol.json")
    inputs = sealed(draw, part)
    cfg = read(topology / "protocol.json")
    ts = read(topology / "done.json")
    base, rf = score_archive(prior, "score_stitch_vertex")
    solution, sf = archive(solved, "solve_stitch_vertex")
    ctrl, cf = score_archive(old, "grade_stitch_vertex")
    if (
        len(inputs) != n
        or pred["code"] != digest(Path(__file__).with_name("draw_port_stream.py"))
        or pred["helpers"] != code()
        or pred["paired"] != digest(paired / "paired.json")
        or pred["solve"] != digest(solved / "all/done.json")
        or pred["input"] != cfg["input"]
        or cfg["code"] != digest(Path(__file__).with_name("score_port_stream.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["reference"] != digest(refs)
        or ts["source"] != digest(topology / "protocol.json")
        or ts["files"]["cases.json"] != digest(topology / "cases.json")
        or not ctrl["full"]
        or ctrl["raw"] != digest(prior / "protocol.json")
        or ctrl["solve"] != digest(solved / "protocol.json")
        or base["input"] != solution["input"]
        or base["refs"] != digest(refs)
        or any(digest(Path("sewable/eval") / k) != v for k, v in base["checks"].items())
    ):
        raise ValueError("Stale source")
    structure_rows = read(topology / "cases.json")
    if len(structure_rows) != 500:
        raise ValueError("Incomplete structures")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_port_stream",
                    "run_free_boundary",
                    "score_stitch_vertex",
                    "grade_stitch_vertex",
                    "solve_shared_lengths",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "score_coupled_images",
                    "rematch_coupled_images",
                    "stitch_topology",
                )
            ),
            "draw": digest(draw / "protocol.json"),
            "topology": digest(topology / "done.json"),
            "prior": digest(prior / "all/done.json"),
            "baseline": digest(old / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        source = checked(draw, inputs, i)
        control = checked(old, cf, i)
        initial = checked(prior, rf, i)
        a = structure_rows[i - 1]
        if (
            a["rank"] != i
            or a["unseen"] != control["unseen"]
            or control["raw"] != rf[name]
            or control["solved"] != sf[name]
        ):
            raise ValueError("Changed order")
        path = out / name
        if not path.exists():
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            truth = reference(ref)
            row = {
                "rank": i,
                "unseen": a["unseen"],
                "source": stamp,
                "drawing": inputs[name],
                "proof": {},
            }
            row["prefix"] = {
                "raw": raw(initial["paired"]),
                **{k: {f: control["paired"][k][f] for f in FIELDS} for k in RULES},
            }
            for m in ALL:
                owner = source["owner"][m]
                if a[m] != a[owner]:
                    raise ValueError("Inconsistent alias")
                if m != owner:
                    row[m] = row[owner]
                elif m != "prefix":
                    row[m], row["proof"][m] = evaluate(
                        ref, target, truth, source["rows"][m], a[m]["exact"]
                    )
                for k in RULES:
                    check(row[m][k], row[m]["raw"], a[m]["exact"])
            record_json(path, json.loads(compact(row)))
        r = read(path)
        if r["source"] != stamp or r["rank"] != i or r["drawing"] != inputs[name]:
            raise ValueError("Stale case")
        del r["proof"]
        rows.append(r)
        files[name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    for key, table in zip(
        ("raw", "summary", "contrasts"), summarize(rows), strict=True
    ):
        file = folder / (key + ".csv")
        write(file, table)
        files[part + "/" + file.name] = digest(file)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "topology", "prior", "solved", "old", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
