"""Cross sealed final coordinates with both pre-projection stitch correspondences."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import check_design, render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_stitch_vertex import sealed
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import displacement
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature

from sewable.gen.stitch_program import compact

BASE = {
    "draw": "draw_conditional_links",
    "curve_draw": "draw_curve_assignment",
    "curve_grade": "grade_curve_assignment",
    "grade_outlines": "grade_relative_outlines",
}
EXTRA = {"orbit_draw": "draw_orbit_margin", "orbit_grade": "grade_orbit_margin"}
PAIRS = {
    "curve": (("graph", "shape"), ("graph", "free"), ("shape", "free")),
    "orbit": (("adaptive", "graph"), ("flat", "graph"), ("adaptive", "flat")),
}
OUTCOMES = ("complete", "verified", "joint")
COMPONENTS = ("geometry2", "assignment2", "total2", "interaction2")


def cross_sets(n0, n1, b00, b10, b01, b11):
    for n, sets in ((n0, (b00, b10)), (n1, (b01, b11))):
        if any(not s.issubset(range(n)) for s in sets):
            raise ValueError("Unexpected seam index")
    a, b, c, d = n0 - len(b00), n0 - len(b10), n1 - len(b01), n1 - len(b11)
    g = (b - a) + (d - c)
    m = (c - a) + (d - b)
    gain0, loss0 = len(b00 - b10), len(b10 - b00)
    gain1, loss1 = len(b01 - b11), len(b11 - b01)
    if g + m != 2 * (d - a) or g != gain0 - loss0 + gain1 - loss1:
        raise ValueError("Inconsistent decomposition")
    return {
        "s00": a,
        "s10": b,
        "s01": c,
        "s11": d,
        "geometry2": g,
        "assignment2": m,
        "total2": 2 * (d - a),
        "interaction2": 2 * (d - b - c + a),
        "gain0": gain0,
        "loss0": loss0,
        "gain1": gain1,
        "loss1": loss1,
    }


def validate(item, trace, z, baseline):
    d = item["drawing"]
    if not z["valid"]:
        if d["status"] == "ok" and item["solution"]["status"] == "ok":
            raise ValueError("Lost a valid solution")
        return None
    if d["status"] != "ok" or item["solution"]["status"] != "ok":
        raise ValueError("Missing solution")
    check_frozen(d, baseline["drawing"])
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    q = restore(p, **item["solution"]["step"])
    ops = trace["ops"]
    links = trace["correspondence"]
    before = compare(p, ops)
    after = compare(q, ops)
    if (
        len(ops) != z["matched"]
        or len(links) != len(p.stitches)
        or sum(link["source"] == "gt_match" for link in links) != len(ops)
        or any(
            link["source"] not in ("gt_match", "unmatched") or link["stitch"] != i
            for i, link in enumerate(links)
        )
        or sorted(before) != trace["bad"]
        or len(after) != z["over"]
        or len(before - after) != z["fixed"]
        or len(after - before) != z["harmed"]
        or int(bool(failures(q))) != z["t1_fail"]
        or displacement(p, q) > 10.00001
    ):
        raise ValueError("Stored geometry failed diagonal replay")
    return q, ops, after, [link.get("gt") for link in links]


def contrast(s0, s1, u, v):
    result = {"both": int(u is not None and v is not None)}
    for k in OUTCOMES:
        result[k + "_gain"] = int(s0[k] < s1[k])
        result[k + "_loss"] = int(s0[k] > s1[k])
    if not result["both"]:
        return result
    q0, t0, b00, c0 = u
    q1, t1, b11, c1 = v
    same = c0 == c1
    if same and (
        t0 != t1 or s0["hits"] != s1["hits"] or s0["full_rule"] != s1["full_rule"]
    ):
        raise ValueError(
            "Identical matches changed reference operations or recovered instructions"
        )
    result.update(
        cross_sets(len(t0), len(t1), b00, compare(q1, t0), compare(q0, t1), b11)
    )
    result["same"] = int(same)
    result["both_complete"] = int(s0["complete"] and s1["complete"])
    result["new_cut"] = int(s0["t1_fail"] < s1["t1_fail"])
    result["fixed_cut"] = int(s0["t1_fail"] > s1["t1_fail"])
    return result


def one(data, sig, stage):
    base = data["draw"]
    frozen = base["drawings"][base["owners"]["joint"]]["entries"]["separate"]
    old = data["curve_draw"]
    prev = data["curve_grade"]
    graded = data[stage + "_grade"]
    check_design(graded["scores"])
    if (
        old["rules"] != frozen["rules"]
        or old["input"] != [sig["draw"], base["input"]]
        or any(
            prev["input"][k] != sig[k] for k in ("curve_draw", "draw", "grade_outlines")
        )
    ):
        raise ValueError("Changed baseline")
    if stage == "orbit":
        new = data["orbit_draw"]
        if (
            new["rules"] != frozen["rules"]
            or new["input"] != [*old["input"], sig["curve_draw"]]
            or any(
                graded["input"][k] != sig[k]
                for k in ("curve_grade", "orbit_draw", "curve_draw", "draw")
            )
            or any(graded["scores"][k] != prev["scores"][k] for k in ("free", "graph"))
        ):
            raise ValueError("Unpaired margin model")
    scores = graded["scores"]
    states = {}
    for k in dict.fromkeys(k for pair in PAIRS[stage] for k in pair):
        if k == "free":
            trace = data["grade_outlines"]["proof"]["free"]
            item = frozen
        else:
            entry = data[("orbit" if k in ("flat", "adaptive") else "curve") + "_draw"][
                "outputs"
            ][k]
            item = {
                "drawing": entry["closed"]["drawing"],
                "solution": entry["solution"],
            }
            trace = graded["proof"][k]["initial"]
        states[k] = validate(item, trace, scores[k], frozen)
    return {
        m + "_" + b: contrast(scores[b], scores[m], states[b], states[m])
        for m, b in PAIRS[stage]
    }


def tables(stage, rows):
    stats = []
    transitions = []
    intervals = []
    for m, b in PAIRS[stage]:
        group = [r["results"][m + "_" + b] for r in rows]
        fixed = [z for z in group if z["both"]]
        if not fixed:
            raise ValueError("Empty cross")
        header = {"method": m, "control": b, "n": len(rows), "crossed": len(fixed)}
        totals = {
            k: sum(z[k] for z in fixed)
            for k in (
                "same",
                "both_complete",
                "new_cut",
                "fixed_cut",
                *COMPONENTS,
                "s00",
                "s10",
                "s01",
                "s11",
                "gain0",
                "loss0",
                "gain1",
                "loss1",
            )
        }
        stats.append({**header, **totals})
        for side in ("gain", "loss"):
            v = [z for z in group if z["verified_" + side]]
            transitions.append(
                {
                    **header,
                    "direction": side,
                    **{k: sum(z[k + "_" + side] for z in group) for k in OUTCOMES},
                    "uncrossed": sum(1 - z["both"] for z in v),
                    "match_change": sum(
                        z["both"] and not z["both_complete"] for z in v
                    ),
                    "both_same": sum(
                        z["both"] and z["both_complete"] and z["same"] for z in v
                    ),
                    "both_changed": sum(
                        z["both"] and z["both_complete"] and not z["same"] for z in v
                    ),
                    "cut_change": sum(
                        z["both"] and z["new_cut" if side == "loss" else "fixed_cut"]
                        for z in v
                    ),
                }
            )
        n = len(fixed)
        weights = np.random.default_rng(1212).multinomial(
            n, np.full(n, 1 / n), size=10000
        )
        val = np.array([[z[k] for k in COMPONENTS] for z in fixed], dtype=float) / 2
        ci = np.quantile(weights @ val / n, [0.025, 0.975], axis=0)
        for k, avg, (lo, hi) in zip(COMPONENTS, val.mean(0), ci.T, strict=True):
            intervals.append(
                {
                    **header,
                    "metric": k[:-1],
                    "avg_ppm": round(avg * 1e6),
                    "lo_ppm": round(lo * 1e6),
                    "hi_ppm": round(hi * 1e6),
                }
            )
    prefix = stage + "cross_"
    return {
        prefix + "counts.csv": stats,
        prefix + "changes.csv": transitions,
        prefix + "intervals.csv": intervals,
    }


def run(root, stage, first, published):
    private(root)
    src = {**BASE, **(EXTRA if stage == "orbit" else {})}
    files = {}
    for name, script in src.items():
        meta, files[name] = inputs(root / name, "all", script)
        if name in ("curve_grade", "orbit_grade"):
            if any(
                digest(root / k / "all/done.json") != v
                for k, v in meta["sources"].items()
            ):
                raise ValueError("Upstream archive changed")
            if any(
                digest(Path("sewable", k + ".py")) != v
                for k, v in meta["modules"].items()
            ):
                raise ValueError("Checker changed")
    out = root / (stage + "_cross")
    plan = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/fixed-stitch-cross.md")),
        "helpers": signature(
            (
                *src.values(),
                "score_stitch_vertex",
                "free_boundary_lengths",
                "guard_cut_geometry",
                "check_plan_evidence",
                "score_coupled_images",
                "solve_local_seam_graph",
            )
        ),
        "sources": {k: digest(root / k / "all/done.json") for k in src},
    }
    part = "first" if first else "all"
    if published:
        archive, manifest = inputs(out, part, "fixed_stitch_cross")
        if archive != plan:
            raise ValueError("Changed audit protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", plan)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, f, i) for k, f in files.items()}
        sig = {k: f[name] for k, f in files.items()}
        result = {
            "source": stamp,
            "rank": i,
            "input": sig,
            "results": one(data, sig, stage),
        }
        if pilot and i in PILOT and checked(out, pilot, i) != result:
            raise ValueError("Changed pilot")
        if published:
            if checked(out, manifest, i) != result:
                raise ValueError("Changed cross")
        else:
            record_json(out / name, result)
        saved[name] = digest(out / name)
        rows.append(result)
        if i % 100 == 0:
            print(i, flush=True)
    report = tables(stage, rows)
    if not published:
        finish(out, part, saved.copy(), report)
    for name, items in report.items():
        f = out / part / name
        if render(items) != f.read_bytes():
            raise ValueError("Wrong table bytes")
        saved[part + "/" + name] = digest(f)
        print(name, digest(f))
    if saved != sealed(out, part):
        raise ValueError("Incomplete archive")
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=PAIRS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
