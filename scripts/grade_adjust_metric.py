"""Score adjustable shared lengths on all generated image designs and compare fixed targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from run_adjust_metric import ARMS
from run_free_boundary import FINAL, grade, mapping_of
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

ALL = (*ARMS, "fixed")
COLS = (
    "generated",
    "valid",
    "matched",
    "complete",
    "over",
    "fixed",
    "harmed",
    "cut_directed",
    "stable_cut",
    "verified",
    "exact_verified",
    "t1_fail",
    "new_cut",
    "over_10",
    "cut_ok",
)
METRICS = (
    "valid",
    "cut_ok",
    "cut_directed",
    "new_cut",
    "over_10",
    "verified",
    "exact_verified",
)


def assess(i, d, item, base, ref, hard, full):
    if (
        not i == item["rank"] == d["rank"] == base["rank"] == hard["rank"]
        or hard["unseen"] != base["unseen"]
    ):
        raise ValueError("Misaligned comparison")
    row = {"rank": i, "unseen": base["unseen"], "proof": {}}
    keys = COLS + (FINAL if full else ())
    row["fixed"] = {k: hard["program"][k] for k in keys}
    if not row["fixed"]["valid"]:
        # Only count evaluated lengths on valid drawings here, including the comparison arm.
        for k in ("matched", "complete", "over", "fixed", "harmed"):
            row["fixed"][k] = 0
    if d["status"] != "ok":
        if item["drawings"] or row["fixed"]["generated"]:
            raise ValueError("Inconsistent failure")
        for arm in ARMS:
            row[arm] = dict.fromkeys(keys, 0)
        return row
    raw = base["plain"]["raw"]
    tr = base["paths"]["trace"]
    before = set(tr["before"])
    ctx = None
    cache = {}
    for arm in ARMS:
        info = item[arm]
        v = dict.fromkeys(keys, 0)
        v["generated"] = 1
        row[arm] = v
        if not info["valid"]:
            continue
        obj = item["drawings"][arm]
        if obj["stitches"] != d["geometry"]["stitches"]:
            raise ValueError("Rewired output")
        s = compact(obj)
        if s in cache:
            row[arm], proof = cache[s]
            if proof is not None:
                row["proof"][arm] = proof
            continue
        q = parse_output(s, "geometry")[0]
        bad = {j for j, t in enumerate(tr["oracle"]) if residual(q, t) > 3}
        v.update(
            {k: info[k] for k in ("valid", "t1_fail", "new_cut", "over_10", "cut_ok")}
        )
        v.update(
            matched=raw["matched"],
            complete=raw["complete"],
            over=len(bad),
            fixed=len(before - bad),
            harmed=len(bad - before),
            cut_directed=int(raw["complete"] and not bad and info["cut_ok"]),
        )
        proof = None
        if full or v["cut_directed"]:
            if ctx is None:
                p = parse_output(compact(d["geometry"]), "geometry")[0]
                ctx = mapping_of(p, ref, tr)
            values, evidence = grade(q, ctx, tr, v)
            if full:
                v.update(values)
            v.update(
                stable_cut=values["stable_cut"],
                verified=values["verified"],
                exact_verified=values["verified"] * raw["exact"],
            )
            proof = {"outcome": values, "evidence": evidence}
            row["proof"][arm] = proof
        cache[s] = (v, proof)
    return row


def summarize(rows, full):
    table = []
    effects = []
    metrics = METRICS + (("t2", "strict", "iou_ppm", "f1_ppm") if full else ())
    for tag, g in groups(rows):
        n = len(g)
        for arm in ALL:
            if any(
                not r[arm]["exact_verified"]
                <= r[arm]["verified"]
                <= r[arm]["stable_cut"]
                <= r[arm]["cut_directed"]
                <= r[arm]["cut_ok"]
                <= r[arm]["valid"]
                <= r[arm]["generated"]
                for r in g
            ):
                raise ValueError("Broken gate")
            v = {k: sum(r[arm][k] for r in g) for k in g[0][arm]}
            if full:
                for k in ("iou_ppm", "f1_ppm"):
                    v[k] = round(v[k] / n)
                v["cd_um"] = round(v["cd_um"] / v["valid"]) if v["valid"] else ""
            table.append(dict(support=tag, n=n, arm=arm, **v))
        for a, b in [("program", k) for k in ALL if k != "program"] + [
            ("robust", "equal"),
            ("robust", "measured"),
        ]:
            delta = np.asarray(
                [
                    [
                        (r[a][k] - r[b][k]) / (1.0e6 if k.endswith("_ppm") else 1.0)
                        for k in metrics
                    ]
                    for r in g
                ]
            )
            for k, z, (mean, lo, hi) in zip(
                metrics, delta.T, interval(delta), strict=True
            ):
                effects.append(
                    {
                        "support": tag,
                        "n": n,
                        "arm": a,
                        "control": b,
                        "metric": k,
                        "higher": int(sum(z > 0)),
                        "lower": int(sum(z < 0)),
                        "tied": int(sum(z == 0)),
                        "ppm": mean,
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
    metrics,
    drawings,
    fixed,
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
    cfg = read(drawings / "protocol.json")
    meta = read(metrics / "sealed.json")
    lock = read(drawings / part / "done.json")
    previous = fixed / ("rematch" if full else "free")
    old = read(previous / part / "done.json")
    check = read(previous / "protocol.json")
    if (
        len(cases) != 500
        or cfg["code"] != digest(Path(__file__).with_name("run_adjust_metric.py"))
        or cfg["source"] != digest(metrics / "sealed.json")
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["geometry"] != digest(Path("sewable/core/geometry.py"))
        or cfg["schema"] != digest(Path("sewable/gen/schema.py"))
        or meta["pred"] != digest(pred / "sealed.json")
        or meta["mode"] != "free"
        or lock["source"] != digest(drawings / "protocol.json")
        or len(lock["files"]) != n
        or old["source"] != digest(previous / "protocol.json")
        or check["baseline"] != digest(baseline / "protocol.json")
        or check["code"] != digest(Path(__file__).with_name("score_metric_edges.py"))
        or check["helpers"] != signature(check["helpers"])
        or read(baseline / "protocol.json")["source"] != digest(pred / "done.json")
    ):
        raise ValueError("Changed source")
    folder = out / ("rematch" if full else "gate")
    folder.mkdir(exist_ok=True, parents=True)
    record_json(
        folder / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": lock["source"],
            "comparison": old["source"],
            "helpers": signature(
                (
                    "run_free_boundary",
                    "solve_shared_lengths",
                    "score_serial_plain",
                    "score_stitch_program",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    if full:
        gate = read(out / "gate" / part / "done.json")
        if gate["source"] != digest(out / "gate/protocol.json"):
            raise ValueError("Changed gate protocol")
    rows = []
    files = {}
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        stamp = [
            digest(drawings / name),
            digest(previous / name),
            digest(baseline / name),
        ]
        base = read(baseline / name)
        control = read(previous / name)
        if (
            stamp[:2] != [lock["files"][name], old["files"][name]]
            or control["source"][1] != stamp[2]
            or base["source"] != digest(original / name)
            or base["unseen"] != unseen[i - 1]
        ):
            raise ValueError("Mismatched input")
        dest = folder / name
        if not dest.exists():
            row = assess(
                i,
                proposals[i - 1][0],
                read(drawings / name),
                base,
                cases[i - 1],
                control,
                full,
            )
            row["source"] = stamp
            record_json(dest, json.loads(compact(row)))
        row = read(dest)
        if row["source"] != stamp or row["rank"] != i or row["unseen"] != unseen[i - 1]:
            raise ValueError("Inconsistent resume")
        if full:
            path = out / "gate" / name
            initial = read(path)
            if digest(path) != gate["files"][name] or any(
                initial[a][k] != row[a][k] for a in ALL for k in COLS
            ):
                raise ValueError("Gate disagreement")
        row.pop("proof")
        rows.append(row)
        files[name] = digest(dest)
        if i % 25 == 0:
            print(folder.name, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    table, effects = summarize(rows, full)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", effects)
    record_json(
        dest / "done.json", {"source": digest(folder / "protocol.json"), "files": files}
    )
    print("complete", folder.name, len(rows), len(table), len(effects), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "serial",
        "original",
        "pred",
        "baseline",
        "metrics",
        "drawings",
        "fixed",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
