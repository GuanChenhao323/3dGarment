"""Measure how much of the closure gap unstitched straight edges can remove."""

import argparse
from pathlib import Path

from free_boundary_lengths import free_edges, optimize, restore
from predict_stitch_program import digest, read, record_json
from replay_t2_sources import read_inputs
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import control, groups
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact

FIELDS = (
    "valid",
    "complete",
    "available",
    "mobile",
    "isolated",
    "joint",
    "turn",
    "gained",
    "exact_gain",
    "within_20",
    "within_50",
)


def radius(p, ops, turn):
    result = optimize(p, ops, turn=turn, hard=True)
    if result is None:
        return None
    q = restore(p, result)
    if any(residual(q, t) > 3.00001 for t in ops):
        raise ValueError("Infeasible witness")
    return result


def sources(pred, grade, solved, first):
    tables, n = read_inputs("serial", pred, grade, first)
    meta = read(solved / "protocol.json")
    part = "first" if first else "all"
    seal = read(solved / part / "done.json")
    if (
        n != (8 if first else 500)
        or meta["source"] != digest(pred / "protocol.json")
        or meta["grade"] != digest(grade / "protocol.json")
        or meta["code"] != digest(Path(__file__).with_name("solve_shared_lengths.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or meta["geometry"] != digest(Path("sewable/core/geometry.py"))
        or seal["source"] != digest(solved / "protocol.json")
        or len(seal["files"]) != n
    ):
        raise ValueError("Changed sources")
    return tables["program"][:n], seal


def run(pred, grade, solved, old, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    stream, seal = sources(pred, grade, solved, first)
    base = read(old / "protocol.json")
    if (
        base["source"] != seal["source"]
        or base["code"] != digest(Path(__file__).with_name("minimum_seam_radius.py"))
        or base["helpers"] != signature(base["helpers"])
    ):
        raise ValueError("Changed feasibility inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(old / "protocol.json"),
            "code": digest(Path(__file__)),
            "solver": digest(Path(__file__).with_name("free_boundary_lengths.py")),
        },
    )
    rows = []
    for i, (d, _) in enumerate(stream, 1):
        name = f"case_{i:03d}.json"
        rec = read(solved / name)
        if (
            rec["source"] != digest(grade / name)
            or i != rec["rank"]
            or digest(solved / name) != seal["files"][name]
        ):
            raise ValueError("Wrong original")
        stats = rec["declared"]
        r = dict(rank=i, unseen=rec["unseen"], **dict.fromkeys(FIELDS, 0))
        r["valid"] = stats["valid"]
        if stats["complete"]:
            prev = read(old / name)
            if prev["source"] != seal["files"][name]:
                raise ValueError("Different reference")
            path = out / name
            if not path.exists():
                p = parse_output(compact(d["geometry"]), "geometry")[0]
                ops = control(read(grade / name))["oracle"]
                fixed = radius(p, ops, False)
                new = radius(p, ops, True)
                record_json(
                    path,
                    {
                        "source": digest(old / name),
                        "free": len(free_edges(p)),
                        "fixed": fixed,
                        "new": new,
                    },
                )
            data = read(path)
            if data["source"] != digest(old / name):
                raise ValueError("Resume mismatch")
            a, b = [
                float("inf") if data[k] is None else data[k]["radius"]
                for k in ("fixed", "new")
            ]
            x = prev["radius"] if prev["radius"] is not None else float("inf")
            if not (x - 1e-4 <= a <= x + 1e-4 and b <= a + 1e-4):
                raise ValueError("Non-nested optima")
            fixed = int(a <= 10.00001)
            free = int(b <= 10.00001)
            if free and prev["mobile"]:
                raise ValueError("Endpoint bound contradicted")
            r.update(
                complete=1,
                available=int(bool(data["free"])),
                mobile=int(not prev["mobile"]),
                isolated=int(not prev["single"]),
                joint=fixed,
                turn=free,
                gained=free - fixed,
                exact_gain=(free - fixed) * stats["exact"],
                within_20=int(b <= 20.00001),
                within_50=int(b <= 50.00001),
            )
        rows.append(r)
    totals = [
        dict(support=tag, n=len(g), **{k: sum(t[k] for t in g) for k in FIELDS})
        for tag, g in groups(rows)
    ]
    write(out / ("first.csv" if first else "all.csv"), totals)
    print("complete", len(rows), len(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "grade", "solved", "old", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
