"""Check which fully matched direct drawings can support all independent reference seams."""

import argparse
from pathlib import Path

from audit_gather_conflicts import merge
from compare_visible_repairs import pair
from direct_gather_mode import CATEGORIES, family
from direct_vertex_control import signatures
from draw_port_stream import archive, checked
from free_boundary_lengths import restore
from grade_port_stream import score_archive
from grade_stitch_vertex import sealed
from guard_cut_geometry import failures
from metric_policy_factorial import restrict
from minimum_seam_radius import isolated
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand

MODES = (
    "reference",
    "measured",
    "program",
    "measured_correct_amount",
    "program_correct_amount",
)


def correct_amount(ops, truth):
    ref = {pair(*op[1:3]): op for op in truth}
    result = []
    for op in ops:
        target = ref[pair(*op[1:3])]
        if op[0] == target[0] == "gather" and tuple(op[1]) == tuple(target[1]):
            result.append(target)
        else:
            result.append(op)
    return result


def solve(p, ops):
    _, blocked = isolated(p, ops)
    sol = None if blocked else radius(p, ops, True)
    ok = int(sol is not None and sol["radius"] <= 10.00001)
    cut = int(ok and not failures(restore(p, sol)))
    return {
        "single": int(bool(blocked)),
        "joint": int(not blocked and not ok),
        "feasible": ok,
        "cut": cut,
    }, sol


def analyze(entry, rules, grade):
    stats = grade["direct"]
    tr = grade["proof"]["direct"]["initial"]
    truth = tr["ops"]
    out = {
        "complete": stats["raw"]["complete"],
        "family": family(truth),
        "verified": stats["program"]["verified"],
        "proof": {},
    }
    if not out["complete"]:
        return out
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    if len(truth) != len(p.stitches) or sorted(compare(p, truth)) != tr["bad"]:
        raise ValueError("Wrong addresses")
    out["reference"], out["proof"]["reference"] = solve(p, truth)
    if out["verified"] > out["reference"]["feasible"]:
        raise ValueError("Cannot rule out an observed solution")
    for m in ("measured", "program"):
        ops = expand(obj, restrict(rules[m]))
        for key, extra in (
            (m, ops),
            (m + "_correct_amount", correct_amount(ops, truth)),
        ):
            out[key], out["proof"][key] = solve(p, merge(truth, extra))
        if (
            not out[m]["feasible"]
            <= out[m + "_correct_amount"]["feasible"]
            <= out["reference"]["feasible"]
        ):
            raise ValueError("Nested systems violated")
    return out


def summarize(rows):
    table = []
    for tag, g in groups(rows):
        for cat in ("all", *CATEGORIES):
            pool = [r for r in g if cat == "all" or r["family"] == cat]
            h = [r for r in pool if r["complete"]]
            for k in MODES:
                counts = {
                    m: sum(r[k][m] for r in h)
                    for m in ("single", "joint", "feasible", "cut")
                }
                if counts["single"] + counts["joint"] + counts["feasible"] != len(h):
                    raise ValueError("Partition failed")
                table.append(
                    {
                        "support": tag,
                        "subset": cat,
                        "method": k,
                        "n": len(pool),
                        "complete": len(h),
                        "observed_program_verified": sum(r["verified"] for r in h),
                        **counts,
                    }
                )
    return table


def run(old, prev, pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    _, of = archive(old, "predict_stitch_vertex")
    ctrl, pf = archive(prev, "predict_reachable_vertex")
    cfg = read(pred / "protocol.json")
    df = sealed(pred, "all")
    score, gf = score_archive(grade, "grade_direct_control")
    if (
        ctrl["vertex"] != digest(old / "all/done.json")
        or ctrl["small"]
        or cfg["prev"] != digest(prev / "all/done.json")
        or cfg["code"] != digest(Path(__file__).with_name("direct_vertex_control.py"))
        or cfg["sources"] != signatures()
        or score["input"] != digest(pred / "protocol.json")
        or len(df) != 500
    ):
        raise ValueError("Unpaired runs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "draw_port_stream",
                    "direct_vertex_control",
                    "direct_gather_mode",
                    "audit_gather_conflicts",
                    "probe_free_boundary",
                    "minimum_seam_radius",
                    "shared_lengths",
                    "free_boundary_lengths",
                    "score_stitch_vertex",
                    "score_stitch_program",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
            "pred": digest(pred / "all/done.json"),
            "grade": digest(grade / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        a = checked(old, of, i)
        b = checked(prev, pf, i)
        d = checked(pred, df, i)
        g = checked(grade, gf, i)
        if (
            b["vertex"] != of[name]
            or d["previous"] != pf[name]
            or g["input"] != df[name]
        ):
            raise ValueError("Different input")
        path = out / name
        if not path.exists():
            record_json(
                path,
                {
                    "source": stamp,
                    "rank": i,
                    "unseen": g["unseen"],
                    **analyze(d["direct"], a["rules"], g),
                },
            )
        row = read(path)
        if row["source"] != stamp or row["rank"] != i:
            raise ValueError("Changed case")
        del row["proof"]
        rows.append(row)
        files[name] = digest(path)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    write(folder / "summary.csv", summarize(rows))
    record_json(
        folder / "done.json",
        {"source": stamp, "files": files, "summary": digest(folder / "summary.csv")},
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "prev", "pred", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
