"""Check paired edit archives, replay displacements and test accepted edits for crossings."""

import argparse
from pathlib import Path

from check_edit_crossings import inspect
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_edit_readback import rows_for, upstream
from draw_port_stream import checked
from edit_neighbors import ARMS, NEW, PLAN, commands, tables
from execute_message_edit import parent, replay
from plan_conditional_links import private
from predict_stitch_program import digest

from sewable.gen.stitch_program import compact


def run(root, published):
    private(root)
    _, files, _ = upstream(root)
    stages = {
        "readback_draw": "draw_edit_readback",
        "audit_edit": "audit_message_edit",
        "readback_grade": "grade_edit_readback",
        "neighbor_draw": "edit_neighbors",
        "neighbor_grade": "edit_neighbors",
    }
    pilot = {}
    for k, script in stages.items():
        meta, f = inputs(root / k, "all", script)
        if k.startswith("neighbor"):
            expected = (
                set(files)
                if k == "neighbor_grade"
                else set(files) - {"audit_edit", "readback_grade"}
            )
            if meta["plan"] != digest(PLAN) or meta["sources"] != {
                t: digest(root / t / "all/done.json") for t in expected
            }:
                raise ValueError("Changed generation or audit")
            if any(
                digest(Path("sewable", t + ".py")) != v
                for t, v in meta["modules"].items()
            ):
                raise ValueError("Module changed")
            pilot[k] = inputs(root / k, "first", script)[1]
        files[k] = f
    rows = []
    crossed = {k: [0, 0] for k in ARMS}
    for i in range(113, 501):
        key = f"case_{i:03d}.json"
        d, e, v, sig = rows_for(root, files, i)
        if i <= 120 and any(f[key] != sig[k] for k, f in pilot.items()):
            raise ValueError("Changed pilot")
        s = {k: checked(root / k, files[k], i) for k in stages}
        blind = s["neighbor_draw"]
        row = s["neighbor_grade"]
        old = s["readback_grade"]
        if (
            blind["input"]
            != {k: v for k, v in sig.items() if k not in stages or k == "readback_draw"}
            or row["input"] != {k: v for k, v in sig.items() if k != "neighbor_grade"}
            or old["input"]
            != {
                k: v
                for k, v in sig.items()
                if k not in ("neighbor_draw", "neighbor_grade", "readback_grade")
            }
            or row["status"] != old["status"]
            or blind["status"] != v["status"]
        ):
            raise ValueError("Changed input")
        rows.append(row)
        if v["status"] != "ok":
            if row["status"] == "stable":
                raise ValueError("Scored missing target")
            continue
        p, ops, j = parent(d, e)
        if compact(commands(p, *ops[j][1:3])) != compact(blind["requests"]):
            raise ValueError("Changed geometric policy")
        if row["status"] != "stable":
            continue
        if any(old[f] != row[f] for f in ("fresh", "complete", "correct")):
            raise ValueError("Different selection")
        for k in ARMS:
            r = row["methods"][k]
            if k not in NEW and r != old["methods"][k]:
                raise ValueError("Changed control")
            src = blind if k in NEW else s["readback_draw"]
            q = replay(p, src["steps"][k])
            if (q is None) != bool(r["failed"]):
                raise ValueError("Invalid replay")
            if r["hit"] and not r["cut_fail"]:
                n = inspect(q, False)["crossed"]
                crossed[k][0] += n
                crossed[k][1] += n * r["full"]
    data = tables(rows, False)
    for name, items in data.items():
        raw = render(items)
        if raw != (root / "neighbor_grade/all" / name).read_bytes() or (
            published and Path("reports", "edit_neighbors_" + name).read_bytes() != raw
        ):
            raise ValueError("Different published scores")
    contrasts = [
        r
        for r in data["pairs.csv"]
        if r["metric"] == "stable_full" and r["control"] in NEW
    ]
    if len(contrasts) != 2:
        raise ValueError("Incomplete decision")
    print(
        "verified",
        len(rows),
        "crossed hits and full",
        crossed,
        "passes",
        all(r["lo_ppm"] > 0 for r in contrasts),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
