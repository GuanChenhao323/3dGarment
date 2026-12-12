"""Evaluate two frozen decisions from one predicted gather distribution against the same reference."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from guard_cut_geometry import failures
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from run_free_boundary import KEYS, assess, grade, mapping_of
from score_joint_runs import effect
from score_modal_gather import EXTRA, split
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact, expand

NEW = ("median", "band")
ARMS = ("equal", "program", "modal_program", *NEW)
COMPARE = (
    ("band", "median"),
    ("band", "program"),
    ("band", "modal_program"),
    ("median", "program"),
    ("median", "modal_program"),
    ("band", "equal"),
)
TYPES = ("gather", "mode", "other", "ordinary")


def metrics(g, p, codes, choices, grid, truth):
    ops = expand(g, restrict(codes))
    if [i for i, t in enumerate(ops) if t[0] == "gather"] != [
        x["index"] for x in choices
    ]:
        raise ValueError("Different predicted gathers")
    lookup = {pair(*t[1:3]): (i, t) for i, t in enumerate(truth)}
    info = []
    for c in choices:
        op = ops[c["index"]]
        item = lookup.get(pair(*op[1:3]))
        if item is None:
            continue
        i, t = item
        if t[0] != "gather" or tuple(t[1]) != tuple(op[1]):
            continue
        receiver = float(p.edge(tuple(op[2])).length())
        if abs(c["length"] - receiver) > 1e-7:
            raise ValueError("Wrong length")
        est = [op[3], 1.1, *[grid[k] for k in c["ids"]]]
        info.append([i, receiver, t[3], est])
    return info


def evaluate(d, r, b, s, draw, ref, grid):
    if (
        len({x["rank"] for x in (d, r, b, s, draw)}) != 1
        or not d["status"] == draw["status"] == r["status"]
    ):
        raise ValueError("Mismatched input")
    row = {
        "rank": d["rank"],
        "unseen": s["unseen"],
        "labels": s["labels"],
        "checks": {},
        "amounts": [],
        "bad": {},
    }
    for m in ARMS[:3]:
        row[m] = s[m]
        row["bad"][m] = s["bad"][m]
    if d["status"] != "ok" or not draw["paths"]:
        if (
            draw["choices"]
            or (d["status"] == "ok" and any(restrict(r["program"])))
            or s["equal"] != s["program"]
        ):
            raise ValueError("Incorrect fallback")
        for m in NEW:
            row[m] = s["equal"]
            row["bad"][m] = s["bad"]["equal"]
        return row
    tr = b["paths"]["trace"]
    truth = tr["oracle"]
    if split(truth) != s["labels"]:
        raise ValueError("Changed reference")
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    row["amounts"] = metrics(obj, p, r["program"], draw["choices"], grid, truth)
    initial = failures(p)
    ctx = mapping_of(p, ref, tr)
    cache = {}
    raw = b["plain"]["raw"]
    for m in NEW:
        ev = draw["paths"][m]
        if ev["status"] != "ok":
            raise ValueError("Unexpected failure, include it explicitly")
        key = compact(ev["step"]) if ev["step"]["factor"] else "unchanged"
        if key in cache:
            other = cache[key]
            row[m] = row[other]
            row["bad"][m] = row["bad"][other]
            row["checks"][m] = row["checks"][other]
            continue
        cache[key] = m
        v, q = assess(p, ev, tr, raw, initial)
        values, proof = grade(q, ctx, tr, v)
        v.update(values)
        v["exact_verified"] = v["verified"] * raw["exact"]
        row["checks"][m] = proof
        row["bad"][m] = [j for j, t in enumerate(truth) if residual(q, t) > 3]
        row[m] = v
    return row


def contrast(rows, kind, a, b):
    observations = []
    for r in rows:
        ids = {
            i
            for i, k in enumerate(r["labels"])
            if k == kind or (kind == "gather" and k != "ordinary")
        }
        x, y = [ids & set(r["bad"][m]) for m in (a, b)]
        observations.append((len(ids), len(x), len(y), len(y - x), len(x - y)))
    data = np.array(observations)
    n, over, prior, fixed, harmed = data.sum(0)
    delta = data[:, 3] - data[:, 4]
    avg, lo, hi = interval(delta[:, None])[0]
    return {
        "kind": kind,
        "n": len(rows),
        "designs": sum(data[:, 0] > 0),
        "method": a,
        "control": b,
        "matched": n,
        "over": over,
        "previous": prior,
        "fixed": fixed,
        "harmed": harmed,
        "higher": sum(delta > 0),
        "lower": sum(delta < 0),
        "ppm": avg,
        "lo_ppm": lo,
        "hi_ppm": hi,
    }


def amounts(rows):
    result = []
    for kind in TYPES[:3]:
        for j, m in enumerate(ARMS[1:]):
            errors = []
            covered = solved = 0
            for r in rows:
                for i, length, truth, est in r["amounts"]:
                    if kind != "gather" and r["labels"][i] != kind:
                        continue
                    errors.append(abs(math.log(est[j] / truth)))
                    covered += int(length * abs(est[j] / truth - 1) <= 3 + 1e-10)
                    solved += int(i not in r["bad"][m])
            result.append(
                {
                    "kind": kind,
                    "method": m,
                    "n": len(rows),
                    "matched": len(errors),
                    "within": covered,
                    "solved": solved,
                    "log_ppm": round(1e6 * np.mean(errors)) if errors else "",
                }
            )
    return result


def tables(rows):
    summary = []
    effects = []
    fields = ("verified", "exact_verified", "over", "t2", "strict", "iou_ppm", "f1_ppm")
    for tag, g in groups(rows):
        for m in ARMS:
            vals = {k: sum(v[m][k] for v in g) for k in KEYS + EXTRA}
            for k in ("iou_ppm", "f1_ppm"):
                vals[k] = round(vals[k] / len(g))
            summary.append(dict(support=tag, n=len(g), method=m, **vals))
        for a, b in COMPARE:
            data = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in fields
                    ]
                    for r in g
                ]
            )
            for k, v, bounds in zip(fields, data.T, interval(data), strict=True):
                effects.append(effect(tag, a, b, k, v, bounds))
    return {
        "summary": summary,
        "contrasts": effects,
        "seams": [contrast(rows, k, a, b) for k in TYPES for a, b in COMPARE],
        "amounts": amounts(rows),
    }


def run(paired, refs, pred, rules, base, archive, modal, grade0, draw, out, first):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    loc = grade0 / "rematch/all/done.json"
    seal = read(loc)
    old = read(archive / "solve/all/done.json")
    cfg = read(grade0 / "protocol.json")
    lock = read(draw / ("first.json" if first else "done.json"))
    meta = read(draw / "protocol.json")
    stamps = [digest(p / "protocol.json") for p in (archive, modal)]
    if (
        seal["source"] != digest(grade0 / "protocol.json")
        or old["source"] != stamps[0]
        or [cfg["stamps"][i] for i in (0, 3)] != stamps
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(modal / "protocol.json")["source"] != digest(rules / "sealed.json")
        or read(rules / "sealed.json")["rules"] != digest(rules / "rules.json")
        or read(rules / "sealed.json")["source"] != digest(pred / "sealed.json")
        or read(pred / "sealed.json")["paired"] != digest(paired / "paired.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
        or meta["pilot"]
        or meta["source"] != digest(rules / "sealed.json")
        or meta["helpers"] != signature(meta["helpers"])
        or meta["code"]
        != digest(Path(__file__).with_name("predict_gather_distribution.py"))
        or lock["source"] != digest(draw / "protocol.json")
    ):
        raise ValueError("Changed archives")
    ds = read(pred / "draw.json")
    rs = read(rules / "rules.json")
    cases = cohort(paired, refs)
    if (
        len(ds) != 500
        or len(rs) != 500
        or len(cases) != 500
        or len(lock["files"]) != (8 if first else 500)
    ):
        raise ValueError("Changed cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_modal_gather",
                    "metric_policy_factorial",
                    "run_free_boundary",
                    "summarize_visual_mates",
                    "score_coupled_images",
                    "score_joint_runs",
                    "rematch_coupled_images",
                )
            ),
            "source": digest(loc),
            "pred": lock["source"],
        },
    )
    stamp = digest(out / "protocol.json")
    records = []
    files = {}
    for i in range(8 if first else 500):
        name = f"case_{i+1:03d}.json"
        path = grade0 / "rematch" / name
        prior = archive / "solve" / name
        row = read(path)
        if (
            row["rank"] != i + 1
            or seal["files"][name] != digest(path)
            or old["files"][name] != digest(prior)
            or row["source"][0] != old["files"][name]
            or read(prior)["source"][0] != digest(base / name)
            or lock["files"][name] != digest(draw / name)
        ):
            raise ValueError("Broken case seal")
        dest = out / name
        if not dest.exists():
            item = evaluate(
                ds[i],
                rs[i],
                read(base / name),
                row,
                read(draw / name),
                cases[i],
                meta["grid"],
            )
            record_json(
                dest,
                json.loads(
                    compact(dict(**item, source=stamp, pred=lock["files"][name]))
                ),
            )
        data = read(dest)
        if (
            data["rank"] != i + 1
            or data["source"] != stamp
            or data["pred"] != lock["files"][name]
        ):
            raise ValueError("Different output")
        for m in ARMS:
            v = data[m]
            if (
                sum(v[k] for k in KEYS[:4]) != 1
                or v["matched"] != len(data["labels"])
                or len(data["bad"][m]) != v["over"]
                or not 0
                <= v["exact_verified"]
                <= v["verified"]
                <= v["stable_cut"]
                <= v["cut_directed"]
                <= v["valid"]
            ):
                raise ValueError("Changed denominator")
        data.pop("checks")
        records.append(data)
        files[name] = digest(dest)
        if (i + 1) % 25 == 0:
            print(i + 1, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    for key, table in tables(records).items():
        write(folder / (key + ".csv"), table)
        print(key, len(table), flush=True)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(records), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "pred",
        "rules",
        "base",
        "archive",
        "modal",
        "grade0",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
