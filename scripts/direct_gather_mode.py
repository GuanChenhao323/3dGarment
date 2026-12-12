"""Separate selecting the gather side from predicting its magnitude on direct drawings."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_vertex_control import signatures
from draw_port_stream import archive, checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, check, score_archive
from grade_stitch_vertex import as_trace, sealed
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_modal_gather import mode, solve
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

HEADS = ("program", "measured")
POLICIES = ("equal", *HEADS, "program_fixed", "measured_fixed")
PAIRS = [(m, m + "_fixed") for m in HEADS] + [
    ("program_fixed", "measured_fixed"),
    ("program", "equal"),
    ("program", "measured"),
    ("program_fixed", "equal"),
]
CATEGORIES = ("ordinary", "modal", "other")


def helpers():
    return signature(
        (
            "solve_modal_gather",
            "grade_port_stream",
            "grade_direct_control",
            "grade_stitch_vertex",
            "run_free_boundary",
            "score_stitch_vertex",
            "score_coupled_images",
            "score_joint_runs",
            "rematch_coupled_images",
            "solve_shared_lengths",
            "summarize_visual_mates",
            "stitch_topology",
            "guard_cut_geometry",
            "score_stitch_program",
        )
    )


def family(ops):
    ratios = {round(op[3], 5) for op in ops if op[0] == "gather"}
    return "ordinary" if not ratios else ("modal" if ratios == {1.1} else "other")


def finish(out, part, files, extra=None):
    folder = out / part
    folder.mkdir(exist_ok=True)
    for name, table in (extra or {}).items():
        write(folder / name, table)
        files[part + "/" + name] = digest(folder / name)
    record_json(
        folder / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(files) - (len(extra) if extra else 0), flush=True)


def predict(data, old, prev, pred, out, first):
    _, of = archive(old, "predict_stitch_vertex")
    ctrl, pf = archive(prev, "predict_reachable_vertex")
    m = read(data / "protocol.json")
    cfg = read(pred / "protocol.json")
    df = sealed(pred, "all")
    if (
        m["pilot"]
        or m["files"]["program.npy"] != digest(data / "program.npy")
        or m["paired"] != cfg["paired"]
        or ctrl["vertex"] != digest(old / "all/done.json")
        or ctrl["small"]
        or cfg["prev"] != digest(prev / "all/done.json")
        or cfg["code"] != digest(Path(__file__).with_name("direct_vertex_control.py"))
        or cfg["sources"] != signatures()
        or len(df) != 500
    ):
        raise ValueError("Wrong inputs")
    value, count, n = mode(np.load(data / "program.npy", allow_pickle=False))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "input": digest(pred / "all/done.json"),
            "train": digest(data / "protocol.json"),
            "value": value,
            "count": count,
            "n": n,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        a = checked(old, of, i)
        b = checked(prev, pf, i)
        d = checked(pred, df, i)
        if b["vertex"] != of[name] or d["previous"] != pf[name]:
            raise ValueError("Wrong case")
        path = out / name
        if not path.exists():
            entry = d["direct"]
            drawing = {"rank": i, **entry["drawing"]}
            paths = solve(
                drawing, {"rank": i, "status": drawing["status"], **a["rules"]}, value
            )["paths"]
            for k in HEADS:
                if (
                    k not in paths
                    and entry["solutions"][k] != entry["solutions"]["equal"]
                ):
                    raise ValueError("Unmatched equality path")
            record_json(
                path, {"source": stamp, "rank": i, "input": df[name], "paths": paths}
            )
        r = read(path)
        if r["source"] != stamp or r["rank"] != i or r["input"] != df[name]:
            raise ValueError("Stale output")
        files[name] = digest(path)
    finish(out, "first" if first else "all", files)


def assess_case(entry, paths, baseline, ref):
    source = baseline["direct"]
    saved = baseline["proof"]["direct"]["initial"]
    d = entry["drawing"]
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    if sorted(compare(p, saved["ops"])) != saved["bad"]:
        raise ValueError("Wrong operations")
    tr = as_trace(saved)
    issues = failures(p)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    exact = int(contour_key(*structure(d["geometry"])) == target)
    row = {"family": family(saved["ops"]), "proof": {}}
    cache = {}
    for k in ("equal", *HEADS):
        row[k] = source[k]
        cache[compact(entry["solutions"][k])] = source[k]
        check(source[k], source["raw"], exact)
    ctx = None
    for m in HEADS:
        ev = paths.get(m, entry["solutions"]["equal"])
        key = compact(ev)
        if key not in cache:
            v, q = assess(p, ev, tr, source["raw"], issues)
            v.update(dict.fromkeys(FINAL, 0))
            if v["valid"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                scores, proof = grade(q, ctx, tr, v)
                v.update(scores, exact_verified=exact * scores["verified"])
                row["proof"][m] = proof
            check(v, source["raw"], exact)
            cache[key] = v
        row[m + "_fixed"] = cache[key]
    return row


def summarize(rows):
    tables = []
    tests = []
    events = []
    for tag, g in groups(rows):
        for m in POLICIES:
            tables.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **aggregate([r[m] for r in g], FIELDS),
                }
            )
        for m, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r[m][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, z, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, m, b, k, z, ci))
            for label in CATEGORIES:
                h = [r for r in g if r["family"] == label]
                c = [r[m]["verified"] - r[b]["verified"] for r in h]
                events.append(
                    {
                        "support": tag,
                        "subset": label,
                        "n": len(h),
                        "method": m,
                        "control": b,
                        "complete": sum(r["equal"]["complete"] for r in h),
                        "before": sum(r[b]["verified"] for r in h),
                        "after": sum(r[m]["verified"] for r in h),
                        "higher": c.count(1),
                        "lower": c.count(-1),
                    }
                )
    return {"summary.csv": tables, "contrasts.csv": tests, "changes.csv": events}


def score(paired, refs, pred, prior, fixed, out, first):
    part = "first" if first else "all"
    meta = read(fixed / "protocol.json")
    cfg = read(pred / "protocol.json")
    ff = sealed(fixed, part)
    df = sealed(pred, "all")
    base, bf = score_archive(prior, "grade_direct_control")
    if (
        len(ff) != (8 if first else 500)
        or meta["input"] != digest(pred / "all/done.json")
        or meta["helpers"] != helpers()
        or meta["code"] != digest(Path(__file__))
        or meta["value"] != 1.1
        or cfg["paired"] != digest(paired / "paired.json")
        or base["input"] != digest(pred / "protocol.json")
    ):
        raise ValueError("Wrong experiment")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "fixed": digest(fixed / "protocol.json"),
            "prior": digest(prior / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: len(ff)], 1):
        name = f"case_{i:03d}.json"
        d = checked(pred, df, i)
        b = checked(prior, bf, i)
        f = checked(fixed, ff, i)
        if b["input"] != df[name] or f["input"] != df[name]:
            raise ValueError("Unpaired inputs")
        path = out / name
        if not path.exists():
            row = assess_case(d["direct"], f["paths"], b, ref)
            record_json(
                path,
                json.loads(
                    compact(
                        {
                            "source": stamp,
                            "rank": i,
                            "unseen": b["unseen"],
                            "fixed": ff[name],
                            **row,
                        }
                    )
                ),
            )
        r = read(path)
        if r["rank"] != i or r["source"] != stamp or r["fixed"] != ff[name]:
            raise ValueError("Stale cache")
        del r["proof"]
        files[name] = digest(path)
        rows.append(r)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(required=True)
    for fn, names in (
        (predict, ("data", "old", "prev", "pred", "out")),
        (score, ("paired", "refs", "pred", "prior", "fixed", "out")),
    ):
        sub = commands.add_parser(fn.__name__)
        for k in names:
            sub.add_argument(k, type=Path)
        sub.add_argument("--first", action="store_true")
        sub.set_defaults(fn=fn)
    args = vars(ap.parse_args())
    if not args["out"].resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    args.pop("fn")(**args)
