"""Blind comparisons of two length initializations by three equally conservative policies."""

import argparse
import json
from pathlib import Path

import numpy as np
from grade_adjust_metric import COLS, METRICS
from metric_policy_factorial import MODES
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, grade, mapping_of
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

PAIRS = (
    ("program", "equal"),
    ("program", "measured"),
    ("measured", "equal"),
    ("program_raw", "equal_raw"),
    ("program_raw", "geometry_raw"),
    ("geometry_raw", "equal_raw"),
    ("program", "program_raw"),
    ("measured", "geometry_raw"),
    ("equal", "equal_raw"),
)


def assess(i, d, base, draw, control, ref, full):
    if (
        not i == d["rank"] == base["rank"] == draw["rank"] == control["rank"]
        or base["unseen"] != control["unseen"]
    ):
        raise ValueError("Unpaired design")
    row = {"rank": i, "unseen": base["unseen"], "proof": {}}
    keys = COLS + (FINAL if full else ())
    if d["status"] != "ok":
        if draw["drawings"] or control["equal"]["generated"]:
            raise ValueError("Failure disagreement")
        for m in MODES:
            row[m] = dict.fromkeys(keys, 0)
        return row
    ctx = None
    raw = base["plain"]["raw"]
    tr = base["paths"]["trace"]
    before = set(tr["before"])
    cache = {}
    for m in MODES:
        info = draw[m]
        if m in draw["reuse"]:
            src = draw["reuse"][m]
            v = control[src]
            if any(
                v[k] != info[k]
                for k in ("valid", "cut_ok", "new_cut", "t1_fail", "over_10")
            ):
                raise ValueError("Reused geometry mismatch")
            row[m] = v
            row["proof"][m] = {"archive": src}
            continue
        v = dict.fromkeys(keys, 0)
        v["generated"] = 1
        row[m] = v
        if not info["valid"]:
            continue
        obj = draw["drawings"][m]
        if obj["stitches"] != d["geometry"]["stitches"]:
            raise ValueError("Changed pairs")
        text = compact(obj)
        if text in cache:
            prev = cache[text]
            row[m] = row[prev]
            row["proof"][m] = {"local": prev}
            continue
        cache[text] = m
        q = parse_output(text, "geometry")[0]
        bad = {j for j, t in enumerate(tr["oracle"]) if residual(q, t) > 3}
        v.update(
            {k: info[k] for k in ("valid", "t1_fail", "new_cut", "cut_ok", "over_10")}
        )
        v.update(
            matched=raw["matched"],
            complete=raw["complete"],
            over=len(bad),
            fixed=len(before - bad),
            harmed=len(bad - before),
            cut_directed=int(raw["complete"] and not bad and info["cut_ok"]),
        )
        if full or v["cut_directed"]:
            if ctx is None:
                p = parse_output(compact(d["geometry"]), "geometry")[0]
                ctx = mapping_of(p, ref, tr)
            values, proof = grade(q, ctx, tr, v)
            if full:
                v.update(values)
            v.update(
                stable_cut=values["stable_cut"],
                verified=values["verified"],
                exact_verified=raw["exact"] * values["verified"],
            )
            row["proof"][m] = {"values": values, "proof": proof}
    if row["program"] != control["robust"] or row["equal"] != control["equal"]:
        raise ValueError("Prior policies changed")
    return row


def summarize(rows, full):
    metrics = METRICS + (("t2", "strict", "iou_ppm", "f1_ppm") if full else ())
    table = []
    effects = []
    for tag, g in groups(rows):
        n = len(g)
        for m in MODES:
            if any(
                not r[m]["exact_verified"]
                <= r[m]["verified"]
                <= r[m]["stable_cut"]
                <= r[m]["cut_directed"]
                <= r[m]["cut_ok"]
                <= r[m]["valid"]
                <= r[m]["generated"]
                for r in g
            ):
                raise ValueError("Bad coverage")
            v = {k: sum(x[m][k] for x in g) for k in g[0][m]}
            if full:
                for k in ("iou_ppm", "f1_ppm"):
                    v[k] = round(v[k] / n)
                v["cd_um"] = round(v["cd_um"] / v["valid"]) if v["valid"] else ""
            table.append(dict(support=tag, n=n, method=m, **v))
        for a, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in metrics
                    ]
                    for r in g
                ]
            )
            for k, z, (avg, lo, hi) in zip(
                metrics, delta.T, interval(delta), strict=True
            ):
                effects.append(
                    {
                        "support": tag,
                        "n": n,
                        "method": a,
                        "control": b,
                        "metric": k,
                        "higher": int(sum(z > 0)),
                        "lower": int(sum(z < 0)),
                        "tied": int(sum(z == 0)),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return table, effects


def run(
    paired,
    refs,
    serial,
    original,
    pred,
    baseline,
    archive,
    graded,
    drawings,
    out,
    first,
    full,
):
    from score_serial_plain import sources

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, proposals, unseen = sources(paired, refs, serial, original, pred)
    n = 8 if first else 500
    part = "first" if first else "all"
    stage = "rematch" if full else "gate"
    old = graded / stage
    meta = read(drawings / "protocol.json")
    prev = read(old / "protocol.json")
    lock = read(drawings / part / "done.json")
    check = read(old / part / "done.json")
    if (
        meta["code"] != digest(Path(__file__).with_name("metric_policy_factorial.py"))
        or prev["code"] != digest(Path(__file__).with_name("grade_adjust_metric.py"))
        or not prev["source"] == meta["source"] == digest(archive / "protocol.json")
        or any(a["helpers"] != signature(a["helpers"]) for a in (meta, prev))
        or lock["source"] != digest(drawings / "protocol.json")
        or check["source"] != digest(old / "protocol.json")
        or read(baseline / "protocol.json")["source"] != digest(pred / "done.json")
        or len(cases) != 500
    ):
        raise ValueError("Changed input protocol")
    folder = out / stage
    folder.mkdir(exist_ok=True, parents=True)
    record_json(
        folder / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": lock["source"],
            "archive": check["source"],
            "helpers": signature(
                (
                    "metric_policy_factorial",
                    "grade_adjust_metric",
                    "run_free_boundary",
                    "score_serial_plain",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    if full:
        gate = read(out / "gate" / part / "done.json")
        if gate["source"] != digest(out / "gate/protocol.json"):
            raise ValueError("Changed gate")
    rows = []
    files = {}
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        stamp = [
            digest(drawings / name),
            digest(old / name),
            digest(baseline / name),
            digest(archive / name),
        ]
        d = read(drawings / name)
        control = read(old / name)
        base = read(baseline / name)
        if (
            stamp[:2] != [lock["files"][name], check["files"][name]]
            or stamp[3] != d["source"]
            or control["source"][0] != stamp[3]
            or control["source"][2] != stamp[2]
            or base["source"] != digest(original / name)
            or base["unseen"] != unseen[i - 1]
        ):
            raise ValueError("Changed sample")
        path = folder / name
        if not path.exists():
            row = assess(i, proposals[i - 1][0], base, d, control, cases[i - 1], full)
            row["source"] = stamp
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if row["source"] != stamp or row["rank"] != i or row["unseen"] != unseen[i - 1]:
            raise ValueError("Unexpected record")
        if full:
            earlier = out / "gate" / name
            saved = read(earlier)
            if digest(earlier) != gate["files"][name] or any(
                saved[m][k] != row[m][k] for k in COLS for m in MODES
            ):
                raise ValueError("Changed gate outcome")
        row.pop("proof")
        rows.append(row)
        files[name] = digest(path)
        if i % 25 == 0:
            print(stage, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    table, effects = summarize(rows, full)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", effects)
    record_json(
        dest / "done.json", {"source": digest(folder / "protocol.json"), "files": files}
    )
    print("complete", stage, len(rows), len(table), len(effects), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "serial",
        "original",
        "pred",
        "baseline",
        "archive",
        "graded",
        "drawings",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
