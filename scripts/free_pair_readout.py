"""Test the paired readout on the original plain drawings with movable free boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import EFFECTS, FINAL, KEYS, assess, attempt, grade, mapping_of
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

HEADS = ("program", "measured", "opener")
ARMS = ("equal", *HEADS, "margin", "declared")


def predictions(obj, extra, p):
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    methods = {"equal": [["seam_equal", *k] for k in keys]}
    for m in HEADS:
        _, ops, _ = parse_output(compact({**obj, "relations": extra[m]}), "program")
        if ops is not None and [pair(*t[1:3]) for t in ops] != keys:
            raise ValueError("Changed seam addresses")
        methods[m] = ops
    methods["margin"] = methods["program"]
    return methods


def project(methods, p):
    cache = {}
    paths = {}
    for m, ops in methods.items():
        tight = bool(m != "margin" and ops and any(t[0] != "seam_equal" for t in ops))
        key = (compact(ops), tight)
        if key not in cache:
            cache[key] = attempt(p, ops, True, tight)
        paths[m] = cache[key]
    return paths


def evaluate(i, d, extra, base, ref, unseen, prior=None):
    if (
        not i == d["rank"] == extra["rank"] == base["rank"]
        or d["status"] != extra["status"]
    ):
        raise ValueError("Unpaired input")
    row = {"rank": i, "unseen": unseen, "paths": {}, "checks": {}}
    if d["status"] != "ok":
        for m in ARMS:
            row[m] = {**dict.fromkeys(KEYS, 0), "generation_rejected": 1}
            if prior is not None:
                row[m].update(dict.fromkeys(FINAL, 0))
        return row
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    if prior is None:
        paths = project(predictions(d["geometry"], extra, p), p)
    else:
        paths = prior["paths"]
    tr = base["paths"]["trace"]
    raw = base["plain"]["raw"]
    if raw["matched"] != len(tr["oracle"]) or sorted(tr["before"]) != [
        j for j, t in enumerate(tr["oracle"]) if residual(p, t) > 3
    ]:
        raise ValueError("Changed original matching")
    if prior is None:
        paths.update(project({"declared": tr["oracle"]}, p))
        row["paths"] = paths
    elif prior["rank"] != i or prior["unseen"] != unseen:
        raise ValueError("Changed solve")
    issues = failures(p)
    ctx = None
    scores = {}
    graded = {}
    for m in ARMS:
        ev = paths[m]
        key = (
            compact(ev["step"])
            if ev["status"] == "ok" and ev["step"]["factor"]
            else ev["status"]
        )
        if prior is None:
            if key not in scores:
                scores[key] = assess(p, ev, tr, raw, issues)
            v, q = scores[key]
            v = dict(v)
        else:
            v = {**prior[m], **dict.fromkeys(FINAL, 0)}
            q = None
        if v["valid"] and (prior is not None or v["cut_directed"]):
            if ctx is None:
                ctx = mapping_of(p, ref, tr)
            if key not in graded:
                if q is None:
                    q = restore(p, **ev["step"])
                graded[key] = grade(q, ctx, tr, v)
            metrics, proof = graded[key]
            if prior is not None:
                if any(metrics[k] != prior[m][k] for k in ("stable_cut", "verified")):
                    raise ValueError("Changed verified outcome")
                v.update(metrics)
            v.update(
                stable_cut=metrics["stable_cut"],
                verified=metrics["verified"],
                exact_verified=metrics["verified"] * raw["exact"],
            )
            row["checks"][m] = {"metrics": metrics, "proof": proof}
        row[m] = v
    if row["declared"]["harmed"]:
        raise ValueError("Reference solve introduced error")
    return row


def report(rows, full):
    table = []
    comparisons = []
    metrics = (*EFFECTS, *(("t2", "strict", "iou_ppm", "f1_ppm") if full else ()))
    for tag, g in groups(rows):
        n = len(g)
        for m in ARMS:
            counts = {k: sum(r[m][k] for r in g) for k in g[0][m]}
            if any(
                sum(r[m][k] for k in KEYS[:4]) != 1
                or not 0
                <= r[m]["verified"]
                <= r[m]["stable_cut"]
                <= r[m]["cut_directed"]
                for r in g
            ):
                raise ValueError("Invalid gate or missing design")
            if full:
                counts["cd_um"] = (
                    round(counts["cd_um"] / counts["valid"]) if counts["valid"] else ""
                )
                for k in ("iou_ppm", "f1_ppm"):
                    counts[k] = round(counts[k] / n)
            table.append(dict(support=tag, n=n, arm=m, **counts))
            if m == "program":
                continue
            diff = np.array(
                [
                    [
                        (r["program"][k] - r[m][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in metrics
                    ]
                    for r in g
                ]
            )
            for k, z, (avg, lo, hi) in zip(
                metrics, diff.T, interval(diff), strict=True
            ):
                comparisons.append(
                    {
                        "support": tag,
                        "n": n,
                        "control": m,
                        "metric": k,
                        "higher": int(sum(z > 0)),
                        "lower": int(sum(z < 0)),
                        "tied": int(sum(z == 0)),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return table, comparisons


def run(
    paired, refs, serial, original, pred, baseline, extra, archive, out, first, full
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    from score_serial_plain import sources

    cases, _, pairs, unseen = sources(paired, refs, serial, original, pred)
    cfg = read(archive / "protocol.json")
    ready = read(archive / "solve/all/done.json")
    meta = read(extra / "sealed.json")
    new = read(extra / "rules.json")
    if (
        len(cases) != 500
        or len(new) != len(cases)
        or meta["source"] != digest(pred / "sealed.json")
        or meta["rules"] != digest(extra / "rules.json")
        or cfg["prediction"] != digest(extra / "sealed.json")
        or cfg["code"] != digest(Path(__file__).with_name("score_pair_readout.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or ready["source"] != digest(archive / "protocol.json")
        or read(baseline / "protocol.json")["source"] != digest(pred / "done.json")
    ):
        raise ValueError("Changed readout input")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sealed": digest(archive / "solve/all/done.json"),
            "baseline": digest(baseline / "protocol.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "score_serial_plain",
                    "run_free_boundary",
                    "free_boundary_lengths",
                    "solve_shared_lengths",
                    "guard_cut_geometry",
                    "minimum_seam_radius",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    part = "first" if first else "all"
    folder = out / ("rematch" if full else "solve")
    folder.mkdir(exist_ok=True)
    if full:
        lock = read(out / "solve" / part / "done.json")
        if lock["source"] != stamp:
            raise ValueError("Changed solve protocol")
    files = {}
    rows = []
    for i, (d, _) in enumerate(pairs[:8] if first else pairs, 1):
        name = f"case_{i:03d}.json"
        base = read(baseline / name)
        old = archive / "solve" / name
        if (
            digest(old) != ready["files"][name]
            or read(old)["rank"] != i
            or base["source"] != digest(original / name)
        ):
            raise ValueError("Changed archive")
        src = [digest(baseline / name), digest(old)]
        prior = None
        if full:
            path = out / "solve" / name
            prior = read(path)
            if digest(path) != lock["files"][name] or prior["source"] != src:
                raise ValueError("Changed solve record")
            src.append(lock["files"][name])
        output = folder / name
        if not output.exists():
            item = evaluate(i, d, new[i - 1], base, cases[i - 1], unseen[i - 1], prior)
            item["source"] = src
            record_json(output, json.loads(compact(item)))
        item = read(output)
        if (
            item["source"] != src
            or item["rank"] != i
            or item["unseen"] != unseen[i - 1]
        ):
            raise ValueError("Changed order")
        rows.append({k: item[k] for k in ("rank", "unseen", *ARMS)})
        files[name] = digest(output)
        if i % 20 == 0:
            print(folder.name, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    table, diffs = report(rows, full)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", diffs)
    record_json(dest / "done.json", {"source": stamp, "files": files})
    print("complete", folder.name, len(rows), len(table), len(diffs), flush=True)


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
        "archive",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
