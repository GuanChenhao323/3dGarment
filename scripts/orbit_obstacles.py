"""Reconcile verification obstacles on newly complete vs shared assignments."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from verify_orbit_screen import audit
from verify_orbit_screen import run as verify

STAGES = ("residual", "cut", "t2", "rematch", "verified_only", "joint")


def first(z):
    if not z["complete"] or not z["valid"]:
        raise ValueError("Expected complete match")
    for k, flag in zip(
        STAGES,
        (z["over"], z["t1_fail"], not z["t2"], not z["verified"], not z["joint"], True),
        strict=True,
    ):
        if flag:
            if z["verified"] != int(k in ("verified_only", "joint")) or z[
                "joint"
            ] != int(k == "joint"):
                raise ValueError("Invalid verification")
            return k
    raise ValueError("Unclassified")


def summarize(group):
    categories = [first(z) for z in group]
    over = [z for z in group if z["over"]]
    result = {
        "n": len(group),
        **{k: categories.count(k) for k in STAGES},
        "any_cut": sum(z["t1_fail"] for z in group),
        "incomplete_rule": sum(not z["full_rule"] for z in group),
        "own_failed": sum(not z["self_pass"] for z in group),
        "over_own_pass": sum(z["self_pass"] for z in over),
        "over_recovered": sum(z["full_rule"] for z in over),
        "over_own_pass_recovered": sum(z["self_pass"] * z["full_rule"] for z in over),
    }
    if sum(result[k] for k in STAGES) != len(group):
        raise ValueError("Partition")
    return result


def tables(rows):
    output = []
    for control in ("graph", "flat", "free"):
        for method, b in (("adaptive", control), (control, "adaptive")):
            for shared in (0, 1):
                group = [
                    r[method]
                    for r in rows
                    if r[method]["complete"] and r[b]["complete"] == shared
                ]
                output.append(
                    {
                        "method": method,
                        "control": b,
                        "shared": shared,
                        **summarize(group),
                    }
                )
    return output


def run(root, pilot, published):
    private(root)
    verify(root, pilot, False)
    folder = root / "orbit_grade"
    part = "first" if pilot else "all"
    _, versions = inputs(folder, part, "grade_orbit_margin")
    archive = sealed(root / "curve_grade", "all")
    rows = []
    for i in PILOT if pilot else range(1, 501):
        item = checked(folder, versions, i)
        audit(item, checked(root / "curve_grade", archive, i))
        rows.append(item["scores"])
    raw = render(tables(rows))
    output = root / "orbit_obstacles" / part
    file = output / "orbitob_stages.csv"
    if not published:
        output.mkdir(parents=True, exist_ok=False)
        with file.open("xb") as f:
            f.write(raw)
    if file.read_bytes() != raw:
        raise ValueError("Archive changed")
    receipt = {
        "plan": digest(Path("docs/orbit-obstacles.md")),
        "code": digest(Path(__file__)),
        "verifier": digest(Path("scripts/verify_orbit_screen.py")),
        "input": digest(folder / part / "done.json"),
        "cases": len(rows),
        "table": digest(file),
    }
    dest = output / "done.json"
    if published and (
        not dest.exists() or Path("reports", file.name).read_bytes() != raw
    ):
        raise ValueError("Public summary missing or changed")
    record_json(dest, receipt)
    print(file.name, digest(file), digest(dest))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
