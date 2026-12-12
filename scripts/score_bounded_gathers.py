"""Score sealed bounded gathers with the original matches, cut checks and independent rematch."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_metric_evidence import exact
from bounded_gathers import HEADS, plan
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, KEYS, assess, grade, mapping_of
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

ARCHIVE = {"equal": "equal", "prior": "program", "anchor": "measured"}
METHODS = (*HEADS, *ARCHIVE)
PAIRS = (
    ("program", "equal"),
    ("program", "measured"),
    ("measured", "equal"),
    ("program", "prior"),
    ("measured", "anchor"),
)


def evaluate(d, r, draw, base, prev, ref, full, gate):
    i = d["rank"]
    if (
        not i == r["rank"] == draw["rank"] == base["rank"] == prev["rank"]
        or d["status"] != r["status"]
    ):
        raise ValueError("Changed input order")
    row = {"rank": i, "kind": draw["kind"], "unseen": prev["unseen"], "checks": {}}
    row.update({k: prev[m] for k, m in ARCHIVE.items()})
    if d["status"] != "ok":
        if draw["kind"] != "generation_rejected" or any(
            not prev[m]["generation_rejected"] for m in (*HEADS, "equal")
        ):
            raise ValueError("Unrecorded failure")
        row.update({m: prev[m] for m in HEADS})
        return row
    kind, reuse, fresh = plan(d["geometry"], r)
    if (
        kind != draw["kind"]
        or reuse != draw["reuse"]
        or set(fresh) != set(draw["paths"])
    ):
        raise ValueError("Changed policy")
    row.update({m: prev[k] for m, k in reuse.items()})
    if fresh:
        p = parse_output(compact(d["geometry"]), "geometry")[0]
        issues = failures(p)
        tr = base["paths"]["trace"]
        raw = base["plain"]["raw"]
        ctx = None
        for m, ev in draw["paths"].items():
            v, q = assess(p, ev, tr, raw, issues)
            if full:
                v.update(dict.fromkeys(FINAL, 0))
            if v["valid"] and (full or v["cut_directed"]):
                if gate and m in gate["checks"]:
                    check = gate["checks"][m]
                else:
                    if ctx is None:
                        ctx = mapping_of(p, ref, tr)
                    metrics, proof = grade(q, ctx, tr, v)
                    check = {"metrics": metrics, "proof": proof}
                row["checks"][m] = check
                w = check["metrics"]
                if full:
                    v.update(w)
                v.update(
                    stable_cut=w["stable_cut"],
                    verified=w["verified"],
                    exact_verified=w["verified"] * raw["exact"],
                )
            row[m] = v
    return row


def check_item(item, gate):
    for m in METHODS:
        v = item[m]
        if (
            sum(v[k] for k in KEYS[:4]) != 1
            or not 0
            <= v["exact_verified"]
            <= v["verified"]
            <= v["stable_cut"]
            <= v["cut_directed"]
            <= v["valid"]
        ):
            raise ValueError("Broken outcome")
        if gate and any(gate[m][k] != v[k] for k in KEYS):
            raise ValueError("Changed gate outcome")
    if item["kind"] == "same" and item["program"] != item["measured"]:
        raise ValueError("Identical predictions scored differently")


def mechanism(rows):
    out = []
    for kind in ("same", "ratio", "direction", "location", "generation_rejected"):
        g = [v for v in rows if v["kind"] == kind]
        if not g:
            continue
        for metric in ("verified", "exact_verified", "cut_directed"):
            z = [v["program"][metric] - v["measured"][metric] for v in g]
            a, b = z.count(1), z.count(-1)
            out.append(
                {
                    "kind": kind,
                    "n": len(g),
                    "metric": metric,
                    "program": sum(v["program"][metric] for v in g),
                    "measured": sum(v["measured"][metric] for v in g),
                    "higher": a,
                    "lower": b,
                    "tied": z.count(0),
                    "p_ppm": round(exact(a, b) * 1000000),
                }
            )
    if sum(v["n"] for v in out) != 3 * len(rows):
        raise ValueError("Missing disagreement type")
    return out


def summarize(rows, full):
    cols = (
        "verified",
        "exact_verified",
        "cut_directed",
        "over",
        "fixed",
        "harmed",
        "t1_fail",
    )
    if full:
        cols += ("t2", "strict", "iou_ppm", "f1_ppm")
    table = []
    effects = []
    for tag, g in groups(rows):
        n = len(g)
        for m in METHODS:
            totals = {k: sum(x[m][k] for x in g) for k in g[0][m]}
            if full:
                for key in ("iou_ppm", "f1_ppm"):
                    totals[key] = round(totals[key] / n)
                totals["cd_um"] = (
                    round(totals["cd_um"] / totals["valid"]) if totals["valid"] else ""
                )
            table.append(dict(support=tag, n=n, method=m, **totals))
        for m, c in PAIRS:
            diff = np.array(
                [
                    [
                        (v[m][k] - v[c][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in cols
                    ]
                    for v in g
                ]
            )
            for k, z, (avg, lo, hi) in zip(cols, diff.T, interval(diff), strict=True):
                a, b = int(sum(z > 0)), int(sum(z < 0))
                effects.append(
                    {
                        "support": tag,
                        "n": n,
                        "method": m,
                        "control": c,
                        "metric": k,
                        "higher": a,
                        "lower": b,
                        "tied": n - a - b,
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "sign_p_ppm": round(exact(a, b) * 1000000),
                    }
                )
    return table, effects, mechanism(rows)


def locked(folder, part, stamp, n):
    v = read(folder / part / "done.json")
    if v["source"] != stamp or len(v["files"]) != n:
        raise ValueError("Broken seal")
    return v["files"]


def run(
    paired,
    refs,
    serial,
    original,
    pred,
    baseline,
    extra,
    previous,
    archive,
    draws,
    out,
    first,
    full,
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    from score_serial_plain import sources

    cases, _, pairs, unseen = sources(paired, refs, serial, original, pred)
    a = read(archive / "protocol.json")
    b = read(draws / "protocol.json")
    r = read(extra / "sealed.json")
    if (
        len(cases) != 500
        or a["sealed"] != digest(previous / "solve/all/done.json")
        or read(previous / "solve/all/done.json")["source"]
        != digest(previous / "protocol.json")
        or read(previous / "protocol.json")["prediction"]
        != digest(extra / "sealed.json")
        or r["rules"] != digest(extra / "rules.json")
        or r["source"] != digest(pred / "sealed.json")
        or b["source"] != digest(extra / "sealed.json")
        or b["code"] != digest(Path(__file__).with_name("bounded_gathers.py"))
        or b["helpers"] != signature(b["helpers"])
        or b["expand"] != digest(Path("sewable/gen/stitch_program.py"))
        or b["geometry"] != digest(Path("sewable/core/geometry.py"))
        or a["baseline"] != digest(baseline / "protocol.json")
        or a["refs"] != digest(refs)
        or a["code"] != digest(Path(__file__).with_name("free_pair_readout.py"))
        or a["helpers"] != signature(a["helpers"])
    ):
        raise ValueError("Unpaired input")
    rules = read(extra / "rules.json")
    n = 8 if first else 500
    part = "first" if first else "all"
    mode = "rematch" if full else "solve"
    archive_seal = digest(archive / "protocol.json")
    old = {
        k: locked(archive / k, "all", archive_seal, 500) for k in ("solve", "rematch")
    }
    ds = locked(draws, part, digest(draws / "protocol.json"), n)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "draws": digest(draws / "protocol.json"),
            "archives": [digest(archive / k / "all/done.json") for k in old],
            "helpers": signature(
                (
                    "score_serial_plain",
                    "audit_metric_evidence",
                    "summarize_visual_mates",
                    "solve_shared_lengths",
                    "rematch_coupled_images",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    gates = locked(out / "solve", part, stamp, n) if full else None
    folder = out / mode
    folder.mkdir(exist_ok=True)
    files = {}
    rows = []
    for i, (d, _) in enumerate(pairs[:n], 1):
        name = f"case_{i:03d}.json"
        draw = read(draws / name)
        base = read(baseline / name)
        prev = read(archive / mode / name)
        src = [ds[name], old[mode][name], digest(baseline / name)]
        if (
            digest(draws / name) != ds[name]
            or draw["source"] != digest(draws / "protocol.json")
            or digest(archive / mode / name) != old[mode][name]
            or prev["source"][0] != src[2]
            or (full and prev["source"][2] != old["solve"][name])
            or prev["unseen"] != unseen[i - 1]
            or base["source"] != digest(original / name)
        ):
            raise ValueError("Changed inputs")
        gate = None
        if full:
            gate = read(out / "solve" / name)
            if digest(out / "solve" / name) != gates[name] or gate["source"] != [
                ds[name],
                old["solve"][name],
                src[2],
            ]:
                raise ValueError("Changed gate")
            src.append(gates[name])
        path = folder / name
        if not path.exists():
            row = evaluate(d, rules[i - 1], draw, base, prev, cases[i - 1], full, gate)
            row["source"] = src
            check_item(row, gate)
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if row["source"] != src or row["rank"] != i or row["unseen"] != unseen[i - 1]:
            raise ValueError("Different output")
        check_item(row, gate)
        files[name] = digest(path)
        rows.append({k: row[k] for k in ("rank", "unseen", "kind", *METHODS)})
        if i % 25 == 0:
            print(mode, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    table, effects, types = summarize(rows, full)
    for name, data in (
        ("summary", table),
        ("contrasts", effects),
        ("mechanism", types),
    ):
        write(dest / (name + ".csv"), data)
    record_json(dest / "done.json", {"source": stamp, "files": files})
    print("complete", mode, n, len(table), len(effects), len(types), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "serial",
        "original",
        "pred",
        "baseline",
        "extra",
        "previous",
        "archive",
        "draws",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
