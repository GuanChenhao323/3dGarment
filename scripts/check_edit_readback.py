"""Verify the public edit counts against the sealed development records."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_edit_readback import PLAN, controls, rows_for, upstream
from draw_port_stream import checked
from execute_message_edit import parent
from grade_edit_readback import ARMS, decision, tables
from plan_conditional_links import private
from predict_stitch_program import digest

from sewable.gen.stitch_program import compact


def check_scores(row, old):
    if old["status"] != row["status"] or row["tags"] != old["tags"]:
        raise ValueError("Changed eligibility")
    if row["status"] != "stable":
        if "methods" in row:
            raise ValueError("An ineligible target received a score")
        return
    if set(row["methods"]) != set(ARMS) or any(
        row[k] != old[k] for k in ("fresh", "complete", "before", "hold", "correct")
    ):
        raise ValueError("Changed subset")
    for k, r in row["methods"].items():
        if k in ("stored", "repeat"):
            ref = old["methods"]["edit" if k == "stored" else k]
            if {f: v for f, v in r.items() if f != "cut_fail"} != ref:
                raise ValueError("Changed baseline")
        if any(r[f] != v for f, v in row["solver"][k].items()):
            raise ValueError("Changed solver status")
        if not (r["full"] <= r["hit"] <= r["same"] <= 1 - r["failed"]) or (
            r["full"] and (r["harmed"] or r["cut_fail"] or not row["complete"])
        ):
            raise ValueError("Inconsistent target score")
        if not r["failed"]:
            if r["same"] != int(r["address"] == old["initial"]):
                raise ValueError("Wrong address")
            if r["error_um"] != 3000 and r["hit"] != int(
                r["same"] and r["error_um"] < 3000
            ):
                raise ValueError("Wrong residual category")


def run(root, published):
    private(root)
    _, files, links = upstream(root)
    out = root / "readback_grade"
    m, ff = inputs(out, "all", "grade_edit_readback")
    for k, script in (
        ("audit_edit", "audit_message_edit"),
        ("readback_draw", "draw_edit_readback"),
    ):
        meta, files[k] = inputs(root / k, "all", script)
        if k == "audit_edit" and m["refs"] != meta["refs"]:
            raise ValueError("Reference changed")
        if k == "readback_draw" and (
            meta["sources"] != links
            or meta["plan"] != m["plan"]
            or meta["paired"] != m["paired"]
        ):
            raise ValueError("Drawing changed")
    if (
        m["sources"] != {k: digest(root / k / "all/done.json") for k in files}
        or m["plan"] != digest(PLAN)
        or any(v != digest(Path("sewable", k + ".py")) for k, v in m["modules"].items())
    ):
        raise ValueError("Stale studies")
    pre = inputs(root / "readback_draw", "first", "draw_edit_readback")[1]
    pilot = inputs(out, "first", "grade_edit_readback")[1]
    rows = []
    keys = set()
    for i in range(113, 501):
        name = f"case_{i:03d}.json"
        keys.add(name)
        d, e, v, sig = rows_for(root, files, i)
        old = checked(root / "audit_edit", files["audit_edit"], i)
        draw = checked(root / "readback_draw", files["readback_draw"], i)
        r = checked(out, ff, i)
        if (
            r["input"] != sig
            or old["input"] != sig["execute_edit"]
            or draw["input"]
            != {
                k: x for k, x in sig.items() if k not in ("readback_draw", "audit_edit")
            }
            or (
                i <= 120
                and (pre[name] != sig["readback_draw"] or pilot[name] != ff[name])
            )
        ):
            raise ValueError("Wrong upstream row")
        if (v["status"] == "ok") != ("solver" in r) or draw["status"] != v["status"]:
            raise ValueError("Dropped parent")
        if "solver" in r:
            p, ops, j = parent(d, e)
            jobs, floor = controls(p, ops, j)
            if (
                compact(jobs) != compact(draw["requests"])
                or r["floor"] != floor
                or draw["index"] != j
            ):
                raise ValueError("Wrong commands")
            for k, status in r["solver"].items():
                source = v if k in ("stored", "repeat") else draw
                arm = "edit" if k == "stored" else k
                if status != {
                    "failed": int(source["steps"][arm]["status"] != "ok"),
                    "cut_fail": source["stats"].get(arm, {}).get("cut_fail", 0),
                }:
                    raise ValueError("Changed cutting or failure outcome")
        check_scores(r, old)
        rows.append(r)
    data = tables(rows, False)
    for name, records in data.items():
        keys.add("all/" + name)
        csv = render(records)
        if (out / "all" / name).read_bytes() != csv or (
            published and Path("reports", "edit_readback_" + name).read_bytes() != csv
        ):
            raise ValueError("Table mismatch")
    if keys != set(ff):
        raise ValueError("Wrong archive size")
    print("verified", len(rows), "stored scalar criterion", decision(data))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
