"""Independently grade protected projections and attribute internal repairs on the original match."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from protected_projection import values
from run_free_boundary import KEYS, assess, grade, mapping_of
from score_gather_distribution import TYPES, contrast
from score_joint_runs import effect
from score_modal_gather import EXTRA, split
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_protected_projection import ARMS, plans
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

BASE = {"equal_count": "equal", "median_count": "median", "posterior": "median"}
ALL = ("equal", "program", "median", "band", *ARMS)
PAIRS = (
    ("equal_count", "equal"),
    ("median_count", "median"),
    ("posterior", "median"),
    ("posterior", "median_count"),
    ("median_count", "equal_count"),
    ("posterior", "equal_count"),
    ("posterior", "program"),
    ("posterior", "band"),
)
STATES = ("constant", "limit", "protected", "unchanged", "cut", "changed")
FLOW = ("added", "unmatched", "rescued", "still_bad", "broken", "retained")


def attribution(ops, truth, improved, old, new):
    lookup = {pair(*t[1:3]): j for j, t in enumerate(truth)}
    if len(lookup) != len(truth):
        raise ValueError("Nonunique reference address")
    v = dict.fromkeys(FLOW, 0)
    for i in improved:
        t = ops[i]
        j = lookup.get(pair(*t[1:3]))
        v["added"] += 1
        if j is None:
            v["unmatched"] += 1
        elif j in old:
            v["still_bad" if j in new else "rescued"] += 1
        else:
            v["broken" if j in new else "retained"] += 1
    return v


def evaluate(d, r, b, score, draw, proposal, ref, grid):
    if (
        len({v["rank"] for v in (d, r, b, score, draw, proposal)}) != 1
        or not d["status"] == r["status"] == draw["status"] == proposal["status"]
    ):
        raise ValueError("Wrong drawing")
    row = {
        "rank": d["rank"],
        "unseen": score["unseen"],
        "labels": score["labels"],
        "bad": {},
        "flow": {},
        "checks": {},
    }
    for m in ALL:
        base = BASE.get(m, m)
        row[m] = score[base]
        row["bad"][m] = score["bad"][base]
    if d["status"] != "ok":
        if proposal["paths"] or not row["equal"]["generation_rejected"]:
            raise ValueError("Unrecorded failure")
        return row
    tr = b["paths"]["trace"]
    truth = tr["oracle"]
    if split(truth) != row["labels"] or set(proposal["paths"]) != set(ARMS):
        raise ValueError("Wrong operation set")
    for k, w in proposal["paths"].items():
        if w["status"] not in STATES or (w["status"] == "changed") != (
            w["step"] is not None
        ):
            raise ValueError("Invalid disposition")
        row["flow"][k] = dict(
            **dict.fromkeys(FLOW, 0),
            status=w["status"],
            expected_ppm=round(1e6 * w["expected"]),
            initial=w["failed"],
        )
    if not any(v["step"] for v in proposal["paths"].values()):
        return row
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    anchors = {
        "equal": proposal["equal_step"],
        "median": (
            draw["paths"]["median"]["step"] if draw["paths"] else proposal["equal_step"]
        ),
    }
    equal = [["seam_equal", *k] for k in sorted(pair(s.a, s.b) for s in p.stitches)]
    median, probs = plans(obj, r["program"], draw["choices"], grid)
    initial = failures(p)
    raw = b["plain"]["raw"]
    ctx = mapping_of(p, ref, tr)
    saved = {}
    done = {}
    for k in ARMS:
        item = proposal["paths"][k]
        if not item["step"]:
            continue
        base = BASE[k]
        ops, prob = (equal, {}) if base == "equal" else (median, probs)
        if base not in saved:
            original = restore(p, **anchors[base])
            bad = {i for i, t in enumerate(truth) if residual(original, t) > 3}
            if bad != set(score["bad"][base]):
                raise ValueError("Different anchor failures")
            saved[base] = (
                original,
                {i for i, t in enumerate(ops) if residual(original, t) > 3},
            )
        anchor, old = saved[base]
        key = compact(item["step"])
        if key not in done:
            v, q = assess(p, {"status": "ok", "step": item["step"]}, tr, raw, initial)
            result, proof = grade(q, ctx, tr, v)
            v.update(result)
            v["exact_verified"] = v["verified"] * raw["exact"]
            bad = [i for i, t in enumerate(truth) if residual(q, t) > 3]
            done[key] = (v, q, proof, bad)
        v, q, proof, bad = done[key]
        new = {i for i, t in enumerate(ops) if residual(q, t) > 3}
        delta = (values(q, ops, prob, grid) - values(anchor, ops, prob, grid)).sum()
        if (
            not new <= old
            or len(old - new) != item["count"]
            or len(old) != item["failed"]
            or abs(delta - item["expected"]) > 1e-7
            or failures(q) - failures(anchor)
        ):
            raise ValueError("Changed protection or gain")
        row["flow"][k].update(
            attribution(ops, truth, old - new, set(row["bad"][base]), set(bad))
        )
        row[k] = v
        row["bad"][k] = bad
        row["checks"][k] = proof
    return row


def tables(rows):
    summary = []
    effects = []
    flows = []
    fields = ("verified", "exact_verified", "over", "t2", "strict", "iou_ppm", "f1_ppm")
    for tag, g in groups(rows):
        for m in ALL:
            vals = {k: sum(v[m][k] for v in g) for k in KEYS + EXTRA}
            for k in ("iou_ppm", "f1_ppm"):
                vals[k] = round(vals[k] / len(g))
            summary.append(dict(support=tag, n=len(g), method=m, **vals))
        for k in ARMS:
            details = [r["flow"][k] for r in g if r["flow"]]
            totals = {
                field: sum(x[field] for x in details)
                for field in (*FLOW, "expected_ppm", "initial")
            }
            flags = {
                field: sum(x["status"] == field for x in details) for field in STATES
            }
            if totals["added"] != sum(totals[z] for z in FLOW[1:]) or sum(
                flags.values()
            ) != len(details):
                raise ValueError("Incomplete partition")
            flows.append(
                dict(
                    support=tag,
                    n=len(g),
                    method=k,
                    valid=len(details),
                    **flags,
                    **totals,
                )
            )
        for a, b in PAIRS:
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
        "seams": [contrast(rows, k, a, b) for k in TYPES for a, b in PAIRS],
        "flow": flows,
    }


def run(
    paired, refs, pred, rules, base, archive, draw, scores, solved, out, first, prefix
):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    if prefix and (first or not 8 <= prefix < 500):
        raise ValueError("Bad prefix")
    lock = read(draw / "done.json")
    meta = read(draw / "protocol.json")
    cfg = read(solved / "protocol.json")
    prior = read(scores / "all/done.json")
    sc = read(scores / "protocol.json")
    control = read(archive / "solve/all/done.json")
    if (
        cfg["helpers"] != signature(cfg["helpers"])
        or cfg["source"] != digest(draw / "done.json")
        or cfg["code"]
        != digest(Path(__file__).with_name("solve_protected_projection.py"))
        or lock["source"] != digest(draw / "protocol.json")
        or meta["source"] != digest(rules / "sealed.json")
        or meta["pilot"]
        or read(rules / "sealed.json")["source"] != digest(pred / "sealed.json")
        or read(rules / "sealed.json")["rules"] != digest(rules / "rules.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
        or read(pred / "sealed.json")["paired"] != digest(paired / "paired.json")
        or prior["source"] != digest(scores / "protocol.json")
        or sc["pred"] != lock["source"]
        or sc["code"]
        != digest(Path(__file__).with_name("score_gather_distribution.py"))
        or control["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
    ):
        raise ValueError("Changed archives")
    n = 8 if first else (prefix or 500)
    if prefix:
        if not (solved / f"case_{n+1:03d}.json").exists():
            raise ValueError("Incomplete prefix")
    else:
        proof = read(solved / ("first.json" if first else "done.json"))
        if (
            proof["source"] != digest(solved / "protocol.json")
            or len(proof["files"]) != n
        ):
            raise ValueError("Different solve")
    ds = read(pred / "draw.json")
    rs = read(rules / "rules.json")
    cases = cohort(paired, refs)
    if (
        not len(ds)
        == len(rs)
        == len(cases)
        == len(lock["files"])
        == len(prior["files"])
        == 500
    ):
        raise ValueError("Changed cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(solved / "protocol.json"),
            "control": digest(scores / "all/done.json"),
            "archive": digest(archive / "solve/all/done.json"),
            "helpers": signature(
                (
                    "protected_projection",
                    "solve_protected_projection",
                    "score_gather_distribution",
                    "score_modal_gather",
                    "score_joint_runs",
                    "score_coupled_images",
                    "run_free_boundary",
                    "rematch_coupled_images",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    records = []
    files = {}
    for i in range(n):
        name = f"case_{i+1:03d}.json"
        src = solved / name
        sha = digest(src)
        hist = archive / "solve" / name
        item = read(src)
        score = read(scores / name)
        if (
            (not prefix and proof["files"][name] != sha)
            or item["stamp"] != digest(solved / "protocol.json")
            or item["source"] != lock["files"][name]
            or digest(draw / name) != lock["files"][name]
            or prior["files"][name] != digest(scores / name)
            or score["pred"] != item["source"]
            or score["rank"] != i + 1
            or control["files"][name] != digest(hist)
            or read(hist)["source"][0] != digest(base / name)
        ):
            raise ValueError("Broken case seal")
        if (
            item["status"] == "ok"
            and item["equal_step"] != read(hist)["paths"]["equal"]["step"]
        ):
            raise ValueError("Different equality solution")
        dest = out / name
        if not dest.exists():
            result = evaluate(
                ds[i],
                rs[i],
                read(base / name),
                score,
                read(draw / name),
                item,
                cases[i],
                meta["grid"],
            )
            record_json(
                dest, json.loads(compact(dict(**result, source=stamp, pred=sha)))
            )
        row = read(dest)
        if row["rank"] != i + 1 or row["source"] != stamp or row["pred"] != sha:
            raise ValueError("Changed output")
        for m in ALL:
            v = row[m]
            if (
                sum(v[k] for k in KEYS[:4]) != 1
                or len(row["labels"]) != v["matched"]
                or len(row["bad"][m]) != v["over"]
                or not 0
                <= v["exact_verified"]
                <= v["verified"]
                <= v["stable_cut"]
                <= v["cut_directed"]
                <= v["valid"]
            ):
                raise ValueError("Changed denominator")
        row.pop("checks")
        records.append(row)
        files[name] = digest(dest)
        if (i + 1) % 25 == 0:
            print(i + 1, flush=True)
    if prefix:
        print("cached", n, flush=True)
        return
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    for key, table in tables(records).items():
        write(folder / (key + ".csv"), table)
        print(key, len(table), flush=True)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "pred",
        "rules",
        "base",
        "archive",
        "draw",
        "scores",
        "solved",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--prefix", type=int, default=0)
    run(**vars(ap.parse_args()))
