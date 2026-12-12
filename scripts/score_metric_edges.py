"""Independent checks for sealed intrinsic length predictions, before and after closure."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from decode_metric_edges import ARMS
from given_graph_radius import ground
from metric_contour import targets
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, grade, mapping_of
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

KEYS = (
    "generated",
    "valid",
    "matched",
    "complete",
    "over",
    "fixed",
    "harmed",
    "pre_pass",
    "cut_directed",
    "stable_cut",
    "verified",
    "exact_verified",
    "t1_fail",
    "new_cut",
    "over_10",
    "cut_ok",
    "endpoints",
    "error_um",
    "vertex_um",
)
METRICS = ("valid", "pre_pass", "cut_ok", "cut_directed", "over", "harmed")
PAIRS = (
    ("independent", "raw"),
    ("equal", "independent"),
    ("program", "equal"),
    ("program", "measured"),
    ("program", "independent"),
    ("program", "raw"),
)


def bad(lengths, truth):
    return [
        j
        for j, t in enumerate(truth)
        if seam_line_residual(t[0], lengths[tuple(t[1])], lengths[tuple(t[2])], *t[3:])
        > 3.0
    ]


def extract(p, ops):
    return {tuple(k): float(p.edge(tuple(k)).length()) for t in ops for k in t[1:3]}


def scores(item, metrics, old, truth, before, complete, goal=None):
    row = {}
    obj = item["drawings"]["raw"]
    raw = extract(old, truth)
    if sorted(before) != bad(raw, truth):
        raise ValueError("Raw residuals changed")
    ref = None
    if goal is not None:
        ref = extract(parse_output(compact(goal), "geometry")[0], truth)
    codes = {
        "independent": None,
        "equal": [0] * len(obj["stitches"]),
        "program": metrics["program"],
        "measured": metrics["measured"],
    }
    for arm in ARMS:
        src = item[arm]
        v = dict.fromkeys(KEYS, 0)
        y = raw if arm == "raw" else targets(obj, metrics["lengths"], codes[arm])
        if arm not in ("raw", "independent") and bad(y, expand(obj, codes[arm])):
            raise ValueError("Projection failed to satisfy proposed operations")
        after = set(bad(y, truth))
        v.update(
            generated=1,
            matched=len(truth),
            complete=complete,
            over=len(after),
            fixed=len(before - after),
            harmed=len(after - before),
            pre_pass=int(complete and not after),
        )
        if ref is not None:
            v.update(
                endpoints=len(ref),
                error_um=round(1000 * sum(abs(y[k] - val) for k, val in ref.items())),
            )
        if src["valid"]:
            q = item["drawings"][arm]
            if q["stitches"] != obj["stitches"]:
                raise ValueError("Changed pairs")
            actual = parse_output(compact(q), "geometry")[0]
            if any(abs(val - actual.edge(k).length()) > 1e-4 for k, val in y.items()):
                raise ValueError("Serialized length mismatch")
            if {j for j, t in enumerate(truth) if residual(actual, t) > 3} != after:
                raise ValueError("Changed errors at closure")
            v.update(
                {
                    k: src[k]
                    for k in ("valid", "t1_fail", "new_cut", "over_10", "cut_ok")
                }
            )
            v["cut_directed"] = v["pre_pass"] * src["cut_ok"]
            if ref is not None:
                errors = [
                    np.linalg.norm(
                        np.asarray(a["verts"]) - np.asarray(b["verts"]), axis=1
                    )
                    for a, b in zip(q["panels"], goal["panels"], strict=True)
                ]
                v["vertex_um"] = round(1000 * np.concatenate(errors).mean())
        row[arm] = v
    return row


def action_key(obj):
    # Topology uses neither 3D placement nor declarations. Re-averaging
    # floating-point placements in the training round trip is not idempotent.
    panels = [{**p, "place": [0.0] * len(p["place"])} for p in obj["panels"]]
    return supervision(
        {**obj, "panels": panels, "relations": [0] * len(obj["stitches"])}
    )[1]


def assess(i, d, r, ref, base, given, full):
    row = {"rank": i, "unseen": base["unseen"], "checks": {}}
    if not i == r["rank"] == d["rank"] == base["rank"]:
        raise ValueError("Mixed design")
    if r["status"] != "ok":
        if d["drawings"] or given:
            raise ValueError("Failure mismatch")
        for m in ARMS:
            row[m] = dict.fromkeys(KEYS + (FINAL if full else ()), 0)
        return row
    obj = d["drawings"]["raw"]
    p = parse_output(compact(obj), "geometry")[0]
    if given:
        g, truth = ground(
            json.loads(target_of(ref)),
            action_key(obj),
        )
        if g["stitches"] != obj["stitches"]:
            raise ValueError("Different given partners")
        before = {j for j, t in enumerate(truth) if residual(p, t) > 3}
        row.update(scores(d, r, p, truth, before, 1, g))
        return row
    tr = base["paths"]["trace"]
    raw = base["plain"]["raw"]
    if not raw["valid"] or raw["matched"] != len(tr["oracle"]):
        raise ValueError("Wrong original score")
    row.update(scores(d, r, p, tr["oracle"], set(tr["before"]), raw["complete"]))
    ctx = None
    cache = {}
    for m in ARMS:
        v = row[m]
        if full:
            v.update(dict.fromkeys(FINAL, 0))
        if not v["valid"] or (not full and not v["cut_directed"]):
            continue
        if ctx is None:
            ctx = mapping_of(p, ref, tr)
        q = d["drawings"][m]
        key = compact(q)
        if key not in cache:
            cache[key] = grade(parse_output(key, "geometry")[0], ctx, tr, v)
        values, proof = cache[key]
        if full:
            v.update(values)
        v.update(
            verified=values["verified"],
            stable_cut=values["stable_cut"],
            exact_verified=values["verified"] * raw["exact"],
        )
        row["checks"][m] = {"values": values, "proof": proof}
    return row


def summarize(rows, given, full):
    metrics = (
        METRICS
        + (() if given else ("verified", "exact_verified"))
        + (("t2", "strict", "iou_ppm", "f1_ppm") if full else ())
    )
    table = []
    effects = []
    for tag, g in groups(rows):
        for arm in ARMS:
            n = len(g)
            v = {k: sum(x[arm][k] for x in g) for k in g[0][arm]}
            if any(
                not x[arm]["verified"]
                <= x[arm]["cut_directed"]
                <= x[arm]["valid"]
                <= x[arm]["generated"]
                for x in g
            ):
                raise ValueError("Inconsistent coverage")
            if given:
                for k in ("verified", "exact_verified", "stable_cut"):
                    v.pop(k)
                v["error_um"] = (
                    round(v["error_um"] / v["endpoints"]) if v["endpoints"] else ""
                )
                v["vertex_um"] = (
                    round(v["vertex_um"] / v["valid"]) if v["valid"] else ""
                )
            else:
                for k in ("error_um", "vertex_um", "endpoints"):
                    v.pop(k)
            if full:
                for k in ("iou_ppm", "f1_ppm"):
                    v[k] = round(v[k] / n)
                v["cd_um"] = round(v["cd_um"] / v["valid"]) if v["valid"] else ""
            table.append(dict(support=tag, n=n, arm=arm, **v))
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
            for key, z, (avg, lo, hi) in zip(
                metrics, delta.T, interval(delta), strict=True
            ):
                effects.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "arm": a,
                        "control": b,
                        "metric": key,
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
    paired, refs, serial, original, pred, baseline, metrics, decoded, out, mode, first
):
    from score_serial_plain import sources

    given = mode == "given"
    full = mode == "rematch"
    src = "given" if given else "free"
    part = "first" if first else "all"
    n = 8 if first else 500
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, proposals, unseen = sources(paired, refs, serial, original, pred)
    path = decoded / src
    meta = read(path / "protocol.json")
    seal = read(path / part / "done.json")
    inp = metrics / src
    cfg = read(inp / "sealed.json")
    study = read(baseline / "protocol.json")
    if (
        len(cases) != 500
        or seal["source"] != digest(path / "protocol.json")
        or len(seal["files"]) != n
        or meta["code"] != digest(Path(__file__).with_name("decode_metric_edges.py"))
        or meta["source"] != digest(inp / "sealed.json")
        or meta["helpers"] != signature(meta["helpers"])
        or meta["schema"] != digest(Path("sewable/gen/schema.py"))
        or meta["geometry"] != digest(Path("sewable/core/geometry.py"))
        or cfg["pred"] != digest(pred / "sealed.json")
        or cfg["data"] != digest(inp / "lengths.json")
        or study["source"] != digest(pred / "done.json")
        or study["control"] != digest(original / "protocol.json")
    ):
        raise ValueError("Changed experiment")
    if given:
        control = paired / "program.val.jsonl"
        if digest(control) != read(paired / "paired.json")["val"]["program"]["sha256"]:
            raise ValueError("Changed declarations")
        truths = list(records(control))
        if len(truths) != 500 or any(
            x["design_id"] != y["design_id"] for x, y in zip(cases, truths, strict=True)
        ):
            raise ValueError("Wrong reference alignment")
        cases = truths
    values = read(inp / "lengths.json")
    if len(values) != 500:
        raise ValueError("Missing predictions")
    folder = out / mode
    folder.mkdir(parents=True, exist_ok=True)
    record_json(
        folder / "protocol.json",
        {
            "mode": mode,
            "code": digest(Path(__file__)),
            "source": seal["source"],
            "baseline": digest(baseline / "protocol.json"),
            "helpers": signature(
                (
                    "metric_contour",
                    "given_graph_radius",
                    "score_stitch_program",
                    "score_serial_plain",
                    "run_free_boundary",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    if full:
        gate = read(out / "free" / part / "done.json")
        if gate["source"] != digest(out / "free/protocol.json"):
            raise ValueError("Changed gate")
    rows = []
    files = {}
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        stamp = [digest(path / name), digest(baseline / name)]
        base = read(baseline / name)
        d = read(path / name)
        if (
            seal["files"][name] != stamp[0]
            or base["source"] != digest(original / name)
            or base["unseen"] != unseen[i - 1]
            or not given
            and d["drawings"].get("raw") != proposals[i - 1][0].get("geometry")
        ):
            raise ValueError("Wrong input")
        dest = folder / name
        if not dest.exists():
            z = assess(i, d, values[i - 1], cases[i - 1], base, given, full)
            z["source"] = stamp
            record_json(dest, json.loads(compact(z)))
        row = read(dest)
        if row["rank"] != i or row["source"] != stamp or row["unseen"] != unseen[i - 1]:
            raise ValueError("Changed result")
        if full:
            saved = out / "free" / name
            old = read(saved)
            if (
                gate["files"][name] != digest(saved)
                or old["source"] != stamp
                or any(row[m][k] != old[m][k] for m in ARMS for k in KEYS)
            ):
                raise ValueError("Replayed gate disagrees")
        row.pop("checks")
        rows.append(row)
        files[name] = digest(dest)
        if i % 25 == 0:
            print(mode, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    table, effects = summarize(rows, given, full)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", effects)
    record_json(
        dest / "done.json", {"source": digest(folder / "protocol.json"), "files": files}
    )
    print("complete", mode, n, len(table), len(effects), flush=True)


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
        "decoded",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("mode", choices=("free", "given", "rematch"))
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
