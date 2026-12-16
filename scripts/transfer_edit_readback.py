"""Follow stable edited targets to two independent geometric conversions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_edit_readback import rows_for, upstream
from draw_port_stream import checked
from execute_message_edit import parent, replay
from grade_edit_readback import ARMS
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from verify_boundary_lengths import export, triangulate

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

STAGES = ("dxf", "rest")
PLAN = Path("docs/edit-transfer.md")


def residual(lengths, ratio):
    err = seam_line_residual("gather", *lengths, ratio)
    return {"um": round(err * 1000), "ok": int(err <= 3)}


def convert(p, ops, edges, ratio, folder):
    out = {}
    for stage in STAGES:
        try:
            if stage == "dxf":
                with TemporaryDirectory(dir=folder) as tmp:
                    lines, issues, warnings = export(p, ops, Path(tmp) / "edit.dxf")
            else:
                lines, issues, warnings = triangulate(p, 25.0)
            out[stage] = {
                "issues": len(issues),
                "warnings": warnings,
                **residual([lines[k] for k in edges], ratio),
            }
        except (ValueError, RuntimeError, ArithmeticError, KeyError) as err:
            out[stage] = {"failure": type(err).__name__}
    return out


def evaluate(d, e, v, a, draw, grade, folder):
    p, ops, j = parent(d, e)
    edges = [tuple(k) for k in ops[j][1:3]]
    ratio = a["amount"] * 1.05
    edited = ops.copy()
    edited[j] = e["target"]
    requests = {"repeat": ops, "stored": edited, **draw["requests"]}
    steps = {
        "repeat": v["steps"]["repeat"],
        "stored": v["steps"]["edit"],
        **draw["steps"],
    }
    reports = {}
    for k in ARMS:
        orig = grade["methods"][k]
        r = {f: orig[f] for f in ("hit", "full", "failed", "same", "cut_fail")}
        reports[k] = r
        q = replay(p, steps[k])
        if (q is None) != bool(r["failed"]):
            raise ValueError("Changed projection")
        if q is None:
            continue
        curve = residual([q.edge(ref).length() for ref in edges], ratio)
        if (
            curve["um"] != orig["error_um"]
            or curve["ok"] * r["same"] != r["hit"]
            or int(bool(failures(q))) != r["cut_fail"]
        ):
            raise ValueError("Different curve or cutting check")
        r["curve_um"] = curve["um"]
        if r["same"] and not r["cut_fail"]:
            r.update(convert(q, requests[k], edges, ratio, folder))
    return reports


def metrics(r):
    failed = r["failed"]
    changed = 1 - failed - r["same"]
    cut = r["same"] * r["cut_fail"]
    valid = 1 - failed - changed - cut
    if not (0 <= r["full"] <= r["hit"] <= r["same"] <= 1 - failed) or (
        r["full"] and cut
    ):
        raise ValueError("Wrong status")
    out = {
        "solver_failed": failed,
        "changed": changed,
        "cut": cut,
        "tested": valid,
        "hit": r["hit"],
        "clean_hit": valid * r["hit"],
        "full": r["full"],
    }
    kept = valid * r["hit"]
    both = valid
    for stage in STAGES:
        if (stage in r) != bool(valid):
            raise ValueError("Missing conversion")
        s = r.get(stage, {})
        usable = int("ok" in s and s["issues"] == 0)
        passed = usable * s.get("ok", 0)
        out[stage + "_failed"] = valid - usable
        out[stage + "_pass"] = passed
        out[stage + "_lost"] = r["hit"] * (usable - passed)
        out[stage + "_gained"] = (1 - r["hit"]) * passed
        kept *= passed
        both *= usable
    out.update(both_valid=both, retained=kept, retained_full=kept * r["full"])
    return out


def tables(rows, first):
    stable = [r for r in rows if r["status"] == "stable"]
    if not first and (len(rows), len(stable), sum(r["fresh"] for r in stable)) != (
        388,
        134,
        46,
    ):
        raise ValueError("Different population")
    if not any(r["rank"] == 116 for r in stable):
        raise ValueError("No pilot witness")
    table = []
    for subset in ("stable", "fresh"):
        part = [r for r in stable if subset == "stable" or r["fresh"]]
        if not part:
            continue
        scores = [{k: metrics(r["results"][k]) for k in ARMS} for r in part]
        for k in ARMS:
            sums = {f: sum(s[k][f] for s in scores) for f in scores[0][k]}
            for f in ("retained", "retained_full"):
                sums[f + "_stored_only"] = sum(s["stored"][f] > s[k][f] for s in scores)
                sums[f + "_other_only"] = sum(s["stored"][f] < s[k][f] for s in scores)
            table.append(
                dict(
                    support="all",
                    metric=subset,
                    method=k,
                    n=len(rows),
                    selected=len(part),
                    **sums,
                )
            )
    return {"scores.csv": table}


def verify_witness(root, files, items):
    for k, arm in (("repeat", "repeat"), ("stored", "edit")):
        name = arm + "_metrics.json"
        if digest(root / name) != files[name]:
            raise ValueError("Trace drift")
        previous = read(root / name)
        r = items[k]
        if r["curve_um"] != previous["curve_um"]:
            raise ValueError("Changed pilot target")
        for stage in STAGES:
            for field in ("um", "issues", "warnings"):
                if previous[stage + "_" + field] != r[stage][field]:
                    raise ValueError("Cannot replay original export or mesh")


def sources(root):
    _, files, links = upstream(root)
    for k, s in (
        ("audit_edit", "audit_message_edit"),
        ("readback_draw", "draw_edit_readback"),
    ):
        _, files[k] = inputs(root / k, "all", s)
        links[k] = digest(root / k / "all/done.json")
    grade, gf = inputs(root / "readback_grade", "all", "grade_edit_readback")
    trace, tf = inputs(root / "trace_edit", "all", "trace_message_edit")
    if (
        grade["sources"] != links
        or trace["rank"] != 116
        or trace["spacing"] != 25
        or trace["source"] != {k: v for k, v in links.items() if k != "readback_draw"}
    ):
        raise ValueError("Changed experiments")
    links.update(
        {
            k: digest(root / k / "all/done.json")
            for k in ("readback_grade", "trace_edit")
        }
    )
    modules = {**grade["modules"], **trace["modules"]}
    if any(digest(Path("sewable", k + ".py")) != x for k, x in modules.items()):
        raise ValueError("Changed evaluation modules")
    modules.update(
        {
            k: digest(Path("sewable", k + ".py"))
            for k in (
                "compile/compiler",
                "compile/dxf",
                "compile/profile",
                "compile/geom",
                "core/geometry",
                "check/seamline",
            )
        }
    )
    info = {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "modules": modules,
        "helpers": {
            **grade["helpers"],
            **trace["helpers"],
            **signature(("grade_edit_readback", "trace_message_edit")),
        },
        "sources": links,
    }
    return info, files, gf, tf


def run(root, first, verify, published):
    private(root)
    info, files, gf, tf = sources(root)
    out = root / "edit_transfer"
    if verify:
        if first or read(out / "protocol.json") != info:
            raise ValueError("Require full, unchanged run")
        ff = inputs(out, "all", "transfer_edit_readback")[1]
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "transfer_edit_readback")[1]
    rows = []
    saved = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, e, v, sig = rows_for(root, files, i)
        a = checked(root / "audit_edit", files["audit_edit"], i)
        draw = checked(root / "readback_draw", files["readback_draw"], i)
        z = checked(root / "readback_grade", gf, i)
        if z["input"] != sig or z["status"] != a["status"]:
            raise ValueError("Unpaired grade")
        row = {"rank": i, "source": stamp, "input": gf[name], "status": z["status"]}
        if z["status"] == "stable":
            row["fresh"] = z["fresh"]
            if verify:
                result = checked(out, ff, i)["results"]
                for k in ARMS:
                    if any(
                        result[k][f] != z["methods"][k][f]
                        for f in ("hit", "full", "same", "failed", "cut_fail")
                    ):
                        raise ValueError("Changed input scores")
            else:
                result = evaluate(d, e, v, a, draw, z, out)
            if i == 116:
                verify_witness(root / "trace_edit", tf, result)
            row["results"] = result
        row = json.loads(compact(row))
        if pilot and i <= 120 and row != checked(out, pilot, i):
            raise ValueError("Changed pilot")
        if verify:
            if checked(out, ff, i) != row:
                raise ValueError("Different record")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if not verify and i % 25 == 0:
            print("processed", i, flush=True)
    data = tables(rows, first)
    if verify:
        from check_plan_evidence import render

        raw = render(data["scores.csv"])
        if (
            set(ff) != set(saved) | {"all/scores.csv"}
            or raw != (out / "all/scores.csv").read_bytes()
            or (
                published
                and raw != Path("reports/edit_transfer_scores.csv").read_bytes()
            )
        ):
            raise ValueError("Changed aggregate")
        print("verified", len(rows))
    else:
        finish(out, "first" if first else "all", saved, data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--published", action="store_true")
    args = ap.parse_args()
    run(args.root, args.first, args.verify or args.published, args.published)
