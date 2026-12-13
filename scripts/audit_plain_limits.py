"""Separate rule conflicts from geometric bounds on autonomously generated drawings."""

import argparse
from pathlib import Path

from audit_direct_feasibility import solve
from audit_gather_conflicts import merge
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from minimum_seam_radius import isolated
from predict_inverse_gather import prior
from predict_stitch_program import digest, record_json
from replay_declared_receiver import STEPS, policies
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_shared_lengths import groups

from sewable.gen.stitch_program import compact, expand

BLOCKS = (
    "rejected",
    "unmatched",
    "chord",
    "direction",
    "joint",
    "residual",
    "cut",
    "rematch",
    "t2_fail",
    "verified",
)
PATHS = ("complete", "reference", "cut_witness", *STEPS)


def stage(row, loose, rigid):
    raw = row["raw"]
    if not raw["valid"]:
        return "rejected"
    if not raw["complete"]:
        return "unmatched"
    if not set(loose) <= set(rigid) or (rigid and row["reference"]):
        raise ValueError("Inconsistent bounds")
    if loose:
        return "chord"
    if rigid:
        return "direction"
    if not row["reference"]:
        return "joint"
    d = row["scores"]["declared"]
    if not d["directed"]:
        return "residual"
    if not d["cut_directed"]:
        return "cut"
    if not d["stable_cut"]:
        return "rematch"
    return "verified" if d["verified"] else "t2_fail"


def flags(row):
    return {
        "complete": row["raw"]["complete"],
        "reference": row["reference"],
        "cut_witness": row["cut_witness"],
        **{m: row["scores"][m]["verified"] for m in STEPS},
    }


def compare(rows):
    table = []
    pairs = []
    for tag, g in groups(rows):
        for key, h in (
            ("all", g),
            ("other", [r for r in g if r["population"] == "other"]),
            (
                "complete_other",
                [r for r in g if r["population"] == "other" and r["plain"]["complete"]],
            ),
        ):
            if not h:
                continue
            bins = {k: sum(r["stage"] == k for r in h) for k in BLOCKS}
            if sum(bins.values()) != len(h):
                raise ValueError("Unclassified case")
            counts = {k: sum(r["plain"][k] for r in h) for k in PATHS}
            if (
                counts["declared"] != bins["verified"]
                or counts["complete"] != len(h) - bins["rejected"] - bins["unmatched"]
            ):
                raise ValueError("Incorrect partition")
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "subset": key,
                    "cases": len(h),
                    "reuse": sum(r["reuse"] for r in h),
                    **bins,
                    **counts,
                    **{
                        "joint_" + m: sum(r["compatible"].get(m, 0) for r in h)
                        for m in STEPS
                    },
                    **{
                        "blocked_" + t: sum(r["reason"] == t for r in h)
                        for t in ("gather", "mixed", "ordinary")
                    },
                }
            )
            if key == "complete_other":
                continue
            for m in PATHS:
                x = [r["plain"][m] - r["greedy"][m] for r in h]
                pairs.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "subset": key,
                        "cases": len(h),
                        "metric": m,
                        "greedy": sum(r["greedy"][m] for r in h),
                        "plain": counts[m],
                        "gain": x.count(1),
                        "loss": x.count(-1),
                        "tie": x.count(0),
                    }
                )
    return {"partition.csv": table, "pairs.csv": pairs}


def diagnose(r, obj, codes, ops):
    reason = "none"
    loose, rigid = [], []
    compatible = dict.fromkeys(STEPS, 0)
    if r["raw"]["complete"]:
        p = parse_output(compact(obj), "geometry")[0]
        if len(ops) != len(p.stitches) or len(ops) != r["raw"]["matched"]:
            raise ValueError("Lost stitches")
        loose, rigid = isolated(p, ops)
        if rigid:
            kinds = {ops[j][0] == "gather" for j in rigid}
            reason = (
                "mixed" if len(kinds) > 1 else "gather" if True in kinds else "ordinary"
            )
        if r["reference"]:
            plans = policies(expand(obj, codes), ops)
            cache = {compact(ops): 1}
            for m, v in plans.items():
                union = merge(ops, v)
                key = compact(union)
                if key not in cache:
                    cache[key] = solve(p, union)[0]["feasible"]
                compatible[m] = cache[key]
            if not compatible["declared"]:
                raise ValueError("Lost feasible reference")
    return {
        "stage": stage(r, loose, rigid),
        "reason": reason,
        "loose": loose,
        "rigid": rigid,
        "compatible": compatible,
    }


def run(base, baseline, draw, grade, old, replay, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, mf = inputs(baseline, "all", "grade_receiver")
    dm, df = inputs(draw, "all", "verify_part_aux")
    gm, gf = inputs(grade, "all", "verify_part_aux")
    _, of = inputs(old, "all", "replay_declared_receiver")
    rm, rf = inputs(replay, part, "replay_part_plain")
    stamps = [digest(t / "all/done.json") for t in (base, baseline, draw, grade, old)]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or [dm["base"], gm["base"]] != stamps[:2]
        or rm["sources"][:2] + rm["sources"][3:] != stamps[2:]
    ):
        raise ValueError("Wrong archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **rm["helpers"],
                **signature(
                    (
                        "replay_part_plain",
                        "audit_gather_conflicts",
                        "minimum_seam_radius",
                        "seam_reach",
                        "probe_free_boundary",
                        "free_boundary_lengths",
                    )
                ),
            },
            "inputs": stamps,
            "replay": digest(replay / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(replay / part / "done.json")},
    )
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        r = checked(replay, rf, i)
        prev = checked(old, of, i)
        d = checked(draw, df, i)
        g = checked(grade, gf, i)
        if (
            r["greedy"] != of[f.name]
            or r["input"] != gf[f.name]
            or d["old"] != bf[f.name]
            or g["input"] != df[f.name]
            or r["reused"] != int(d["use"]["sum"] == "prefix")
        ):
            raise ValueError("Lost pairing")
        obj = codes = ops = None
        if r["raw"]["complete"]:
            if r["reused"]:
                src = checked(base, bf, i)
                check = checked(baseline, mf, i)
                if check["input"] != bf[f.name] or prev["grade"] != mf[f.name]:
                    raise ValueError("Wrong greedy trace")
                obj = src["independent"]["drawing"]["geometry"]
                codes = src["rules"]["independent"]
                ops = check["proof"]["independent"]["initial"]["ops"]
            else:
                entry = d["entries"]["sum"]
                obj = entry["drawing"]["geometry"]
                codes = entry["rules"]["independent"]
                ops = g["proof"]["sum"]["initial"]["ops"]
        row = {
            "source": stamp,
            "input": rf[f.name],
            "rank": i,
            "unseen": r["unseen"],
            "population": r["population"],
            "reuse": r["reused"],
            "plain": flags(r),
            "greedy": flags(prev),
            **diagnose(r, obj, codes, ops),
        }
        record_json(f, row)
        rows.append(row)
        files[f.name] = digest(f)
    finish(out, part, files, compare(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "draw", "grade", "old", "replay", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
