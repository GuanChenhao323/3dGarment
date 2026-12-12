"""Compare predictions from a single plain backbone with the cached controls on identical drawings."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, grade, mapping_of
from score_serial_plain import sources
from score_stitch_program import parse_output
from score_visual_archive import rule_hits
from seam_fragments import signature
from shared_lengths import materialize
from solve_shared_lengths import FIELDS, attempt, groups, stats
from summarize_visual_mates import interval, write
from train_pair_readout import ARMS, helpers

from sewable.gen.stitch_program import compact

CONTROLS = {"equal": "equal", "cross": "visual_program", "declared": "declared"}
ALL = (*CONTROLS, *ARMS)
KEYS = (
    *FIELDS,
    "stable_cut",
    "verified",
    "exact_verified",
    "correct_role",
    "correct_non_equal",
    "correct_gather",
    "ref_non_equal",
    "ref_gather",
    "false_non_equal",
)
METRICS = (
    "over",
    "harmed",
    "t1_fail",
    "directed",
    "stable_cut",
    "verified",
    "exact_verified",
    "correct_non_equal",
    "correct_gather",
)


def quality(ops, truth):
    lookup = {pair(*op[1:3]): op for op in ops}
    other = [t for t in truth if t[0] != "seam_equal"]
    role, gather = rule_hits(ops, truth)
    correct, _ = rule_hits(ops, other)
    return {
        "correct_role": role,
        "correct_non_equal": correct,
        "correct_gather": gather,
        "ref_non_equal": len(other),
        "ref_gather": sum(t[0] == "gather" for t in truth),
        "false_non_equal": sum(
            t[0] == "seam_equal" and lookup[pair(*t[1:3])][0] != "seam_equal"
            for t in truth
        ),
    }


def solve(i, d, previous, extra, baseline, old, control, ref):
    if not (
        i
        == d["rank"]
        == previous["rank"]
        == extra["rank"]
        == baseline["rank"]
        == old["rank"]
        == control["rank"]
        and extra["status"] == previous["status"] == d["status"]
    ):
        raise ValueError("Mixed studies")
    row = {"rank": i, "unseen": old["unseen"], "paths": {}, "checks": {}}
    if d["status"] != "ok":
        for m in ALL:
            row[m] = {**dict.fromkeys(KEYS, 0), "generation_rejected": 1}
        return row
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    initial = failures(p)
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    operations = {"equal": [["seam_equal", *k] for k in keys]}
    for m in ("cross", *ARMS):
        codes = previous["visual_program"] if m == "cross" else extra[m]
        _, ops, _ = parse_output(compact({**obj, "relations": codes}), "program")
        if ops is not None and [pair(*t[1:3]) for t in ops] != keys:
            raise ValueError("Changed stitch order")
        operations[m] = ops
    cache = {}
    for m in ("equal", "cross", *ARMS):
        ops = operations[m]
        key = compact(ops)
        if m in CONTROLS:
            cache[key] = old["paths"][CONTROLS[m]]
        if key not in cache:
            cache[key] = attempt(p, ops)
        row["paths"][m] = dict(cache[key])
    tr = baseline["paths"]["trace"]
    truth = tr["oracle"]
    operations["declared"] = truth
    row["paths"]["declared"] = old["paths"]["declared"]
    before = set(tr["before"])
    base = baseline["plain"]["raw"]
    ctx = None
    saved = {}
    for m in ALL:
        ev = row["paths"][m]
        if m in CONTROLS:
            v = old[CONTROLS[m]]
        else:
            v = stats(p, ev, truth, before, initial, base)
        result = {**dict.fromkeys(KEYS, 0), **v}
        if v["valid"]:
            result.update(quality(operations[m], truth))
            if v["cut_directed"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                signature = compact(ev["step"])
                if signature not in saved:
                    q = materialize(p, **ev["step"])
                    saved[signature] = grade(q, ctx, tr, result)
                values, check = saved[signature]
                result.update(
                    stable_cut=values["stable_cut"],
                    verified=values["verified"],
                    exact_verified=values["verified"] * base["exact"],
                )
                row["checks"][m] = {"values": values, "evidence": check}
        if m in CONTROLS and any(
            result[k] != control[CONTROLS[m]][k]
            for k in ("verified", "stable_cut", "exact_verified")
        ):
            raise ValueError("Original successes changed")
        row[m] = result
    return row


def rematch(i, d, baseline, source, ref):
    row = {"rank": i, "unseen": source["unseen"], "paths": {}}
    ctx = None
    cache = {}
    for m in ALL:
        v = source[m]
        row[m] = {**v, **dict.fromkeys(FINAL, 0)}
        if not v["valid"]:
            continue
        if ctx is None:
            tr = baseline["paths"]["trace"]
            p = parse_output(compact(d["geometry"]), "geometry")[0]
            ctx = mapping_of(p, ref, tr)
        step = source["paths"][m]["step"]
        sig = compact(step) if step["factor"] else "raw"
        if sig not in cache:
            cache[sig] = grade(materialize(p, **step), ctx, tr, v)
        metrics, proof = cache[sig]
        if any(metrics[k] != v[k] for k in ("stable_cut", "verified")):
            raise ValueError("Different stable outcome")
        row["paths"][m] = proof
        row[m].update(metrics)
    return row


def summarize(rows, full):
    table = []
    diffs = []
    metrics = METRICS + (("t2", "strict", "iou_ppm", "f1_ppm") if full else ())
    for tag, g in groups(rows):
        n = len(g)
        for m in ALL:
            x = {k: sum(r[m][k] for r in g) for k in g[0][m]}
            if sum(x[k] for k in FIELDS[:4]) != n:
                raise ValueError("Missing input")
            x["max_vertex_um"] = max(r[m]["max_vertex_um"] for r in g)
            if full:
                for k in ("iou_ppm", "f1_ppm"):
                    x[k] = round(x[k] / n)
                x["cd_um"] = round(x["cd_um"] / x["valid"]) if x["valid"] else ""
            table.append(dict(support=tag, n=n, arm=m, **x))
        for b in ALL:
            if b == "program":
                continue
            delta = np.array(
                [
                    [
                        (r["program"][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in metrics
                    ]
                    for r in g
                ]
            )
            for k, z, (avg, lo, hi) in zip(
                metrics, delta.T, interval(delta), strict=True
            ):
                diffs.append(
                    {
                        "support": tag,
                        "n": n,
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
    return table, diffs


def run(
    paired, refs, serial, original, pred, baseline, previous, extra, out, first, full
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, pairs, unseen = sources(paired, refs, serial, original, pred)
    cfg = read(previous / "protocol.json")
    archive = read(baseline / "protocol.json")
    meta = read(extra / "sealed.json")
    if (
        len(cases) != 500
        or meta["source"] != digest(pred / "sealed.json")
        or meta["helpers"] != helpers()
        or meta["rules"] != digest(extra / "rules.json")
        or meta["code"] != digest(Path(__file__).with_name("predict_pair_readout.py"))
        or archive["source"] != digest(pred / "done.json")
        or archive["control"] != digest(original / "protocol.json")
        or cfg["baseline"] != digest(baseline / "protocol.json")
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["code"] != digest(Path(__file__).with_name("plain_shared_lengths.py"))
        or cfg["geometry"] != digest(Path("sewable/core/geometry.py"))
    ):
        raise ValueError("Changed source")
    new = read(extra / "rules.json")
    if len(new) != len(cases):
        raise ValueError("Lost designs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(previous / "protocol.json"),
            "prediction": digest(extra / "sealed.json"),
            "helpers": signature(
                (
                    "score_serial_plain",
                    "run_free_boundary",
                    "score_visual_archive",
                    "solve_shared_lengths",
                    "shared_lengths",
                    "guard_cut_geometry",
                )
            ),
        },
    )
    proof = digest(out / "protocol.json")
    folder = out / ("rematch" if full else "solve")
    folder.mkdir(exist_ok=True)
    part = "first" if first else "all"
    seals = {k: read(previous / k / part / "done.json") for k in ("solve", "stable")}
    if any(z["source"] != digest(previous / "protocol.json") for z in seals.values()):
        raise ValueError("Broken seal")
    if full:
        locked = read(out / "solve" / part / "done.json")
        if locked["source"] != proof:
            raise ValueError("Changed protocol")
    files = {}
    rows = []
    for i, (d, r) in enumerate(pairs[:8] if first else pairs, 1):
        name = f"case_{i:03d}.json"
        base = read(baseline / name)
        old = read(previous / "solve" / name)
        ctrl = read(previous / "stable" / name)
        if (
            any(seals[k]["files"][name] != digest(previous / k / name) for k in seals)
            or ctrl["source"] != seals["solve"]["files"][name]
            or old["source"] != digest(baseline / name)
            or base["source"] != digest(original / name)
            or old["unseen"] != unseen[i - 1]
        ):
            raise ValueError("Changed comparison")
        stamp = seals["stable"]["files"][name]
        if full:
            source = out / "solve" / name
            if (
                digest(source) != locked["files"][name]
                or read(source)["source"] != stamp
            ):
                raise ValueError("Changed solve")
            stamp = locked["files"][name]
        path = folder / name
        if not path.exists():
            row = (
                rematch(i, d, base, read(source), cases[i - 1])
                if full
                else solve(i, d, r, new[i - 1], base, old, ctrl, cases[i - 1])
            )
            row["source"] = stamp
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if row["rank"] != i or row["source"] != stamp or row["unseen"] != unseen[i - 1]:
            raise ValueError("Broken resume")
        row.pop("paths")
        row.pop("checks", None)
        rows.append(row)
        files[name] = digest(path)
        if i % 20 == 0:
            print(folder.name, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    table, comparisons = summarize(rows, full)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", comparisons)
    record_json(dest / "done.json", {"source": proof, "files": files})
    print("complete", folder.name, len(rows), len(table), len(comparisons), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "serial",
        "original",
        "pred",
        "baseline",
        "previous",
        "extra",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--full", action="store_true")
    run(**vars(p.parse_args()))
