"""Reconstruct orbit results and apply the development screen to unrounded totals."""

import argparse
from pathlib import Path

from check_plan_evidence import check_design, render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_orbit_margin import SOURCES, source_part, source_stamps, tables
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read

ARMS = ("free", "graph", "flat", "adaptive")
GATES = (
    ("verified", "graph", 1),
    ("verified", "flat", 1),
    ("complete", "graph", 1),
    ("joint", "graph", 0),
    ("joint", "flat", 0),
    ("iou_ppm", "free", 0),
    ("f1_ppm", "free", 0),
    ("t1_fail", "free", 0),
)


def decide(scores):
    if len(scores) != 500:
        raise ValueError("Need 500 paired inputs")
    result = []
    for k, b, minimum in GATES:
        a = sum(s["adaptive"][k] for s in scores)
        c = sum(s[b][k] for s in scores)
        delta = (c - a) if k == "t1_fail" else (a - c)
        result.append(
            {
                "metric": k,
                "control": b,
                "n": len(scores),
                "adaptive_sum": a,
                "control_sum": c,
                "oriented_diff": delta,
                "required": minimum,
                "passed": int(delta >= minimum),
            }
        )
    return result


def audit(r, control):
    check_design(r["scores"])
    for k in ("tags", "reason", "target"):
        if r[k] != control[k]:
            raise ValueError("Mismatched cases")
    for arm in ARMS:
        a, z = r["raw"][arm], r["scores"][arm]
        if arm in ("free", "graph") and (
            z != control["scores"][arm] or a != control["raw"][arm]
        ):
            raise ValueError("Baseline changed")
        if (
            sum(
                z[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
            != 1
        ):
            raise ValueError("Missing failure")
        if z["valid"] and (
            a["complete"] != z["complete"]
            or a["matched"] != z["matched"]
            or a["over"] - z["fixed"] + z["harmed"] != z["over"]
        ):
            raise ValueError("Seam accounting")


def run(root, first, published):
    private(root)
    out = root / "orbit_grade"
    part = "first" if first else "all"
    meta, files = inputs(out, part, "grade_orbit_margin")
    folder = root / "orbit_draw"
    draw, draw_files = inputs(folder, part, "draw_orbit_margin")
    if (
        meta["plan"] != digest(Path("docs/orbit-training.md"))
        or draw["plan"] != meta["plan"]
    ):
        raise ValueError("Missing protocol")
    if (
        draw["fit"] != digest(root / "orbit_fit/full/done.json")
        or draw["paired"] != meta["paired"]
    ):
        raise ValueError("Stale fit")
    prior = read(root / "curve_grade/protocol.json")
    if any(prior[k] != meta[k] for k in ("paired", "refs", "modules")):
        raise ValueError("Changed evaluation inputs")
    if any(digest(Path("sewable", k + ".py")) != v for k, v in meta["modules"].items()):
        raise ValueError("Changed evaluation")
    if source_stamps(root) != {**meta["sources"], "orbit_draw": meta["draw_pilot"]}:
        raise ValueError("Stale source")
    if read(out / (part + "_draw.json")) != {
        "source": digest(out / "protocol.json"),
        "draw": digest(folder / part / "done.json"),
    }:
        raise ValueError("Stale drawing stage")
    upstream = {k: sealed(root / k, source_part(k, first)) for k in SOURCES}
    pilot = sealed(out, "first")
    draw_pilot = sealed(folder, "first")
    rows = []
    expected = set()
    for i in PILOT if first else range(1, 501):
        key = f"case_{i:03d}.json"
        r = checked(out, files, i)
        control = checked(root / "curve_grade", upstream["curve_grade"], i)
        if r["input"] != {k: v[key] for k, v in upstream.items()}:
            raise ValueError("Wrong paired hashes")
        if i in PILOT and (
            files[key] != pilot[key] or draw_files[key] != draw_pilot[key]
        ):
            raise ValueError("Pilot changed")
        audit(r, control)
        expected.add(key)
        rows.append(r)
    if not first and (
        any(sum(k in r["tags"] for r in rows) != n for k, n in STRATA.items())
        or len({r["target"] for r in rows}) != 325
    ):
        raise ValueError("Wrong cohort")
    for name, items in tables(rows, first).items():
        path = out / part / name
        expected.add(part + "/" + name)
        if path.read_bytes() != render(items):
            raise ValueError("Could not regenerate table")
        if (
            published
            and Path("reports", "orbit_" + name).read_bytes() != path.read_bytes()
        ):
            raise ValueError("Public mismatch")
        print("orbit_" + name, digest(path))
    if set(files) != expected:
        raise ValueError("Unexpected files")
    if not first:
        gates = decide([r["scores"] for r in rows])
        for g in gates:
            print(g["metric"], g["control"], g["oriented_diff"], g["passed"])
        print("advance", all(g["passed"] for g in gates))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true")
    group.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
