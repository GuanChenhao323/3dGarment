"""Measure the incremental value of continuous ratios over the same predicted gather addresses."""

import argparse
import json
from pathlib import Path

import numpy as np
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, KEYS, assess, grade, mapping_of
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

OLD = ("equal", "program", "measured")
NEW = ("modal_program", "modal_measured")
METHODS = OLD + NEW
PAIRS = (
    ("program", "modal_program"),
    ("measured", "modal_measured"),
    ("modal_program", "equal"),
    ("modal_measured", "equal"),
    ("modal_program", "modal_measured"),
)
TYPES = ("mode", "other", "ordinary")
EXTRA = ("t2", "strict", "iou_ppm", "f1_ppm", "lost", "reassigned")


def split(ops):
    return [
        (
            "ordinary"
            if t[0] != "gather"
            else ("mode" if abs(t[3] - 1.1) < 1e-7 else "other")
        )
        for t in ops
    ]


def steps(m, old, history, modal):
    if m in NEW:
        return modal["paths"].get(m[6:], history["paths"]["equal"])
    if m in old["paths"]:
        return old["paths"][m]
    return history["paths"][old["reuse"].get(m, m)]


def evaluate(d, ref, base, old, history, prev, modal, gate, full):
    if (
        len({v["rank"] for v in (d, base, old, history, prev, modal)}) != 1
        or d["status"] != modal["status"]
    ):
        raise ValueError("Mixed inputs")
    row = {
        "rank": d["rank"],
        "unseen": prev["unseen"],
        "checks": {},
        "bad": {},
        "labels": [],
    }
    if d["status"] != "ok":
        for m in METHODS:
            row[m] = dict(prev["equal"])
            row["bad"][m] = []
        return row
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    tr = base["paths"]["trace"]
    ops = tr["oracle"]
    row["labels"] = split(ops)
    raw = base["plain"]["raw"]
    initial = failures(p)
    cache = {}
    ctx = None
    for m in METHODS:
        ev = steps(m, old, history, modal)
        if ev["status"] != "ok":
            raise ValueError("Explicit failure accounting required")
        key = compact(ev["step"]) if ev["step"]["factor"] else "unchanged"
        if key in cache:
            other = cache[key]
            row[m] = dict(row[other])
            row["bad"][m] = row["bad"][other]
            if other in row["checks"]:
                row["checks"][m] = row["checks"][other]
        else:
            if m in OLD:
                v = dict(prev[m])
                q = restore(p, **ev["step"])
            else:
                v, q = assess(p, ev, tr, raw, initial)
                if full:
                    v.update(dict.fromkeys(FINAL, 0))
                if full or v["cut_directed"]:
                    if gate and m in gate["checks"]:
                        check = gate["checks"][m]
                    else:
                        if ctx is None:
                            ctx = mapping_of(p, ref, tr)
                        values, proof = grade(q, ctx, tr, v)
                        check = {"values": values, "proof": proof}
                    row["checks"][m] = check
                    s = check["values"]
                    if full:
                        v.update(s)
                    v.update(
                        verified=s["verified"],
                        stable_cut=s["stable_cut"],
                        exact_verified=s["verified"] * raw["exact"],
                    )
            row["bad"][m] = [j for j, t in enumerate(ops) if residual(q, t) > 3]
            row[m] = v
            cache[key] = m
        if (
            (m in OLD and row[m] != prev[m])
            or len(row["bad"][m]) != row[m]["over"]
            or row[m]["matched"] != len(ops)
        ):
            raise ValueError("Altered reference match or residual")
    return row


def partitions(rows):
    for name in TYPES:
        yield name, [{i for i, t in enumerate(x["labels"]) if t == name} for x in rows]


def contrasts(rows):
    table = []
    for tag, masks in partitions(rows):
        for a, b in PAIRS:
            arms = []
            for x, mask in zip(rows, masks, strict=True):
                ma, mb = (set(x["bad"][m]) & mask for m in (a, b))
                arms.append((len(mb - ma), len(ma - mb), len(mask), len(ma), len(mb)))
            data = np.array(arms)
            good, bad, total, wrong, prior = data.sum(0)
            delta = data[:, 0] - data[:, 1]
            left, lo, hi = interval(delta[:, None])[0]
            table.append(
                {
                    "kind": tag,
                    "n": len(rows),
                    "designs": int(sum(data[:, 2] > 0)),
                    "method": a,
                    "control": b,
                    "matched": total,
                    "over": wrong,
                    "previous": prior,
                    "fixed": good,
                    "harmed": bad,
                    "higher": int(sum(delta > 0)),
                    "lower": int(sum(delta < 0)),
                    "ppm": left,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                }
            )
    return table


def report(rows, full):
    t = []
    e = []
    cols = ("verified", "exact_verified", "fixed", "harmed", "over") + (
        ("t2", "strict", "iou_ppm", "f1_ppm") if full else ()
    )
    for tag, g in groups(rows):
        n = len(g)
        for m in METHODS:
            v = {k: sum(x[m][k] for x in g) for k in KEYS + (EXTRA if full else ())}
            if full:
                for k in ("iou_ppm", "f1_ppm"):
                    v[k] = round(v[k] / n)
            t.append(dict(support=tag, n=n, method=m, **v))
        for a, b in PAIRS:
            diff = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in cols
                    ]
                    for r in g
                ]
            )
            for k, z, bounds in zip(cols, diff.T, interval(diff), strict=True):
                e.append(effect(tag, a, b, k, z, bounds))
    return t, e, contrasts(rows)


def run(paired, refs, pred, baseline, archive, draw, grade0, modal, out, first, full):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg = read(grade0 / "protocol.json")
    md = read(modal / "protocol.json")
    mode = "rematch" if full else "solve"
    part = "first" if first else "all"
    paths = [
        archive / "solve/all/done.json",
        draw / "all/done.json",
        grade0 / mode / "all/done.json",
        modal / ("first.json" if first else "done.json"),
    ]
    stamps = [digest(v / "protocol.json") for v in (archive, draw, grade0, modal)]
    locks = [read(t) for t in paths]
    if (
        any(lock["source"] != s for lock, s in zip(locks, stamps, strict=True))
        or cfg["archives"][0] != digest(paths[0])
        or cfg["draws"] != stamps[1]
        or cfg["code"] != digest(Path(__file__).with_name("score_bounded_gathers.py"))
        or md["code"] != digest(Path(__file__).with_name("solve_modal_gather.py"))
        or md["source"] != read(draw / "protocol.json")["source"]
        or md["helpers"] != signature(md["helpers"])
        or md["value"] != 1.1
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(archive / "protocol.json")["baseline"]
        != digest(baseline / "protocol.json")
        or read(baseline / "protocol.json")["source"] != digest(pred / "done.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
        or read(pred / "sealed.json")["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed input")
    cases = cohort(paired, refs)
    ds = read(pred / "draw.json")
    if len(ds) != 500 or len(cases) != 500:
        raise ValueError("Changed cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "stamps": stamps,
            "helpers": signature(
                (
                    "run_free_boundary",
                    "score_joint_runs",
                    "free_boundary_lengths",
                    "solve_shared_lengths",
                    "score_coupled_images",
                    "summarize_visual_mates",
                    "rematch_coupled_images",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pre = read(out / "solve" / part / "done.json") if full else None
    folder = out / mode
    folder.mkdir(exist_ok=True)
    files = {}
    rows = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        name = f"case_{i:03d}.json"
        src = [k / name for k in (archive / "solve", draw, grade0 / mode, modal)]
        proof = [digest(k) for k in src]
        if proof != [v["files"][name] for v in locks]:
            raise ValueError("Broken input seal")
        hist, old, prev, d = map(read, src)
        if (
            hist["source"][0] != digest(baseline / name)
            or prev["source"][0] != proof[1]
            or prev["rank"] != i
        ):
            raise ValueError("Archive mismatch")
        gate = None
        if full:
            path = out / "solve" / name
            if pre["source"] != stamp or pre["files"][name] != digest(path):
                raise ValueError("Changed gate")
            gate = read(path)
        path = folder / name
        if not path.exists():
            item = evaluate(
                ds[i - 1], c, read(baseline / name), old, hist, prev, d, gate, full
            )
            record_json(
                path, json.loads(compact(dict(**item, source=proof, stamp=stamp)))
            )
        row = read(path)
        if row["source"] != proof or row["stamp"] != stamp or row["rank"] != i:
            raise ValueError("Different output")
        if full and (
            gate["bad"] != row["bad"]
            or any(row[m][k] != gate[m][k] for m in METHODS for k in KEYS)
        ):
            raise ValueError("Different score")
        row.pop("checks")
        files[name] = digest(path)
        rows.append(row)
        if i % 50 == 0:
            print(mode, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    t, e, s = report(rows, full)
    write(dest / "summary.csv", t)
    write(dest / "contrasts.csv", e)
    write(dest / "seams.csv", s)
    record_json(dest / "done.json", {"source": stamp, "files": files})
    print("complete", mode, len(rows), len(t), len(e), len(s), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "pred",
        "baseline",
        "archive",
        "draw",
        "grade0",
        "modal",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
