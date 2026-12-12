"""Check independent directed residuals after sew-line flattening and XPBD boundary sampling."""

import argparse
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_protected_projection import plans
from solve_shared_lengths import groups
from summarize_visual_mates import write

from sewable.check.seamline import seam_line_residual
from sewable.compile.compiler import flatten_edges
from sewable.compile.profile import CompileProfile
from sewable.gen.stitch_program import compact
from sewable.pipeline.mesh import edge_segment_counts, points_at_fractions

METHODS = ("raw", "equal_count", "median_count")
STAGES = ("analytic", "flat", "metric", "mesh25", "mesh10")


def archive_data(pred, rules, base, archive, draw, solutions, grade):
    proof = read(grade / "all/done.json")
    cfg = read(grade / "protocol.json")
    control = read(archive / "solve/all/done.json")
    lock = read(solutions / "done.json")
    ds = read(draw / "done.json")
    meta = read(draw / "protocol.json")
    if (
        proof["source"] != digest(grade / "protocol.json")
        or cfg["source"] != digest(solutions / "protocol.json")
        or cfg["archive"] != digest(archive / "solve/all/done.json")
        or control["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or lock["source"] != cfg["source"]
        or read(solutions / "protocol.json")["source"] != digest(draw / "done.json")
        or ds["source"] != digest(draw / "protocol.json")
        or meta["source"] != digest(rules / "sealed.json")
        or read(rules / "sealed.json")["source"] != digest(pred / "sealed.json")
        or read(rules / "sealed.json")["rules"] != digest(rules / "rules.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Different source")
    drawings = read(pred / "draw.json")
    rs = read(rules / "rules.json")
    if not len(drawings) == len(rs) == len(proof["files"]) == 500:
        raise ValueError("Wrong split")

    def load(i):
        name = f"case_{i:03d}.json"
        b = archive / "solve" / name
        d, r = drawings[i - 1], rs[i - 1]
        s = read(grade / name)
        z = read(solutions / name)
        if (
            digest(grade / name) != proof["files"][name]
            or digest(b) != control["files"][name]
            or read(b)["source"][0] != digest(base / name)
            or digest(solutions / name) != s["pred"]
            or s["pred"] != lock["files"][name]
            or digest(draw / name) != ds["files"][name]
            or z["source"] != ds["files"][name]
            or not d["rank"] == s["rank"] == r["rank"] == z["rank"] == i
        ):
            raise ValueError("Changed case")
        if d["status"] != "ok":
            if s["labels"] or not s["median_count"]["generation_rejected"]:
                raise ValueError("Unaccounted failure")
            return s, [], {}
        raw = read(base / name)
        tr = raw["paths"]["trace"]
        obj = d["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        u = read(draw / name)
        eq = [["seam_equal", *k] for k in sorted(pair(t.a, t.b) for t in p.stitches)]
        med = plans(obj, r["program"], u["choices"], meta["grid"])[0]
        arms = {"raw": (p, None, set(tr["before"]))}
        for m, ops in (("equal_count", eq), ("median_count", med)):
            step = z["paths"][m]["step"]
            if not step:
                step = (
                    u["paths"]["median"]["step"]
                    if m == "median_count" and u["paths"]
                    else z["equal_step"]
                )
            arms[m] = (restore(p, **step), ops, set(s["bad"][m]))
        return s, tr["oracle"], arms

    return load


def length(points):
    v = np.asarray(points, float)
    if len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("Invalid polyline")
    return float(np.linalg.norm(np.diff(v, axis=0), axis=1).sum())


def metric(poly):
    return np.array([[float(f"{x:.2f}") for x in pt] for pt in poly])


def mesh_lengths(p, h):
    counts = edge_segment_counts(p, h)
    return {
        key: length(points_at_fractions(p.edge(key), np.arange(n + 1) / n))
        if n
        else 0.0
        for key, n in counts.items()
    }


def lengths(p):
    cfg = CompileProfile()
    if cfg.decimals != 2 or cfg.unit_scale != 1:
        raise ValueError("Expected metric profile")
    values = {k: {} for k in STAGES}
    for k, panel in p.panels.items():
        parts = flatten_edges(panel, cfg)
        for i, (edge, poly) in enumerate(zip(panel.edges, parts, strict=True)):
            pts = np.vstack([poly[:-1], parts[(i + 1) % len(parts)][0]])
            values["analytic"][k, i] = float(edge.length())
            values["flat"][k, i] = length(pts)
            values["metric"][k, i] = length(metric(pts))
    for h in (25, 10):
        values[f"mesh{h}"] = mesh_lengths(p, h)
    return values


def errors(lines, ops):
    return [
        seam_line_residual(
            t[0], lines[tuple(t[1])], lines[tuple(t[2])], t[3] if len(t) > 3 else None
        )
        for t in ops
    ]


def failed(v):
    return {i for i, value in enumerate(v) if value > 3}


def evaluate(score, truth, arms):
    row = {
        "rank": score["rank"],
        "unseen": score["unseen"],
        "verified": {},
        "errors": {},
        "labels": score["labels"],
    }
    for m, (p, _, old) in arms.items():
        v = {k: errors(lines, truth) for k, lines in lengths(p).items()}
        if failed(v["analytic"]) != old or len(row["labels"]) != len(truth):
            raise ValueError("Wrong analytic replay")
        row["verified"][m] = int(m != "raw" and score[m]["verified"])
        row["errors"][m] = v
    return row


def summarize(rows):
    out = []
    for support, subset in groups(rows):
        for m in METHODS:
            valid = [v for v in subset if v["errors"]]
            for stage in STAGES:
                totals = dict.fromkeys(
                    (
                        "matched",
                        "previous",
                        "over",
                        "fixed",
                        "harmed",
                        "gather_harmed",
                        "verified",
                        "lost",
                        "changed",
                        "near",
                        "far",
                    ),
                    0,
                )
                for row in valid:
                    scores = row["errors"][m]
                    a, b = failed(scores["analytic"]), failed(scores[stage])
                    totals["matched"] += len(scores[stage])
                    totals["previous"] += len(a)
                    totals["over"] += len(b)
                    totals["fixed"] += len(a - b)
                    totals["harmed"] += len(b - a)
                    totals["changed"] += int(a != b)
                    totals["verified"] += row["verified"][m]
                    totals["lost"] += int(row["verified"][m] and bool(b))
                    for i in b - a:
                        totals["gather_harmed"] += int(row["labels"][i] != "ordinary")
                        totals["near" if scores["analytic"][i] >= 2.98 else "far"] += 1
                out.append(
                    dict(
                        support=support,
                        method=m,
                        stage=stage,
                        n=len(subset),
                        valid=len(valid),
                        **totals,
                    )
                )
    return out


def dependencies():
    return {
        "helpers": signature(
            (
                "solve_protected_projection",
                "free_boundary_lengths",
                "score_stitch_program",
            )
        ),
        "modules": {
            f: digest(Path("sewable") / (f + ".py"))
            for f in (
                "compile/compiler",
                "compile/profile",
                "core/geometry",
                "check/seamline",
                "pipeline/mesh",
            )
        },
    }


def run(pred, rules, base, archive, draw, solutions, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    load = archive_data(pred, rules, base, archive, draw, solutions, grade)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(grade / "all/done.json"),
            **dependencies(),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        path = out / name
        if not path.exists():
            row = evaluate(*load(i))
            record_json(path, dict(row, source=stamp))
        row = read(path)
        if row["source"] != stamp or row["rank"] != i:
            raise ValueError("Changed output")
        files[name] = digest(path)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    write(folder / "summary.csv", summarize(rows))
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "rules", "base", "archive", "draw", "solutions", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
