"""Apply the unchanged blind evaluator to edge-vector generation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from decode_metric_edges import area
from direct_gather_mode import finish
from draw_closed_lengths import ARMS
from draw_design_pool import prior_entry
from draw_port_stream import checked
from grade_closed_lengths import grade_one as evaluate_case
from grade_closed_lengths import summarize as aggregate_results
from predict_inverse_gather import prior
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from solve_shared_lengths import groups


def changes(z):
    """The base coordinates are the frozen decoder's predictions, before integration."""
    d = z["drawing"]
    if d["status"] != "ok":
        return None
    verts = np.asarray(z["start"])
    sizes = [len(p["verts"]) for p in d["geometry"]["panels"]]
    if sum(sizes) != len(verts) or len(z["vectors"]) != len(verts):
        raise ValueError("Panel sizes")
    start = np.split(verts, np.cumsum(sizes)[:-1])
    vec = np.split(np.asarray(z["vectors"]), np.cumsum(sizes)[:-1])
    ends = []
    for x, y, p in zip(start, vec, d["geometry"]["panels"], strict=True):
        new = np.asarray(p["verts"])
        delta = (new - new.mean(0)) - (x - x.mean(0))
        edges = np.roll(new, -1, axis=0) - new
        ends.append(
            (
                np.abs(delta).sum(1).max(),
                area(x) * area(new) <= 0,
                np.linalg.norm(y.sum(0)),
                np.linalg.norm(edges - y, axis=1).sum(),
            )
        )
    return {
        "valid": 1,
        "panels": len(ends),
        "flips": sum(int(t[1]) for t in ends),
        "reversed": int(any(t[1] for t in ends)),
        "edges": len(verts),
        "open_um": round(1000 * sum(t[2] for t in ends)),
        "change_um": round(1000 * sum(t[3] for t in ends)),
        "centered_um": round(1000 * max(t[0] for t in ends)),
        "shift_um": z["shift_um"],
    }


def grade_one(task):
    record, name, stamp = evaluate_case(task)
    record["delta"] = {m: changes(task[-1]["drafts"][m]) for m in ARMS}
    return record, name, stamp


def movement(rows):
    table = []
    for tag, g in groups(rows):
        for m in ARMS:
            v = [r["delta"][m] for r in g if r["delta"][m] is not None]
            if len(v) != sum(r["scores"][m]["raw_valid"] for r in g):
                raise ValueError("Changed denominator")
            d = np.asarray([r["shift_um"] for r in v])
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{
                        k: sum(r[k] for r in v)
                        for k in (
                            "valid",
                            "panels",
                            "flips",
                            "reversed",
                            "edges",
                            "open_um",
                            "change_um",
                            "centered_um",
                            "shift_um",
                        )
                    },
                    "over10": int((d > 10000).sum()),
                    "over20": int((d > 20000).sum()),
                    "median_um": round(float(np.median(d))) if v else 0,
                    "p90_um": round(float(np.percentile(d, 90))) if v else 0,
                }
            )
    return table


def summarize(rows):
    return {**aggregate_results(rows), "motion.csv": movement(rows)}


def run(paired, refs, base, draw, prior_grade, replay, pred, out, first, workers):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, df = inputs(draw, "all", "verify_part_aux")
    gm, gf = inputs(prior_grade, "all", "verify_part_aux")
    rm, rf = inputs(replay, "all", "replay_part_plain")
    pm, pf = inputs(pred, part, "draw_panel_vectors")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["small"]
        or pm["paired"] != digest(paired / "paired.json")
        or not gm["refs"] == rm["refs"] == digest(refs)
        or pm["inputs"][1:] != [digest(t / "all/done.json") for t in (base, draw)]
        or rm["sources"][:2]
        != [digest(t / "all/done.json") for t in (draw, prior_grade)]
    ):
        raise ValueError("Wrong frozen archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **rm["helpers"],
                **signature(
                    (
                        "draw_panel_vectors",
                        "grade_closed_lengths",
                        "decode_metric_edges",
                        "draw_closed_lengths",
                        "train_panel_vectors",
                        "grade_direct_control",
                        "draw_design_pool",
                        "train_closed_lengths",
                        "solve_local_seam_graph",
                        "audit_direct_feasibility",
                        "grade_port_stream",
                        "replay_part_plain",
                        "free_boundary_lengths",
                        "probe_free_boundary",
                        "score_joint_runs",
                        "summarize_visual_mates",
                    )
                ),
            },
            "checks": {
                k: digest(Path("sewable/eval") / k)
                for k in ("metrics.py", "sewability.py")
            },
            "reference": digest(replay / "all/done.json"),
            "pred": digest(pred / "protocol.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    tasks = []
    n = 8 if first else 500
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        b, d, g, r, v = [
            checked(t, z, i)
            for t, z in (
                (base, bf),
                (draw, df),
                (prior_grade, gf),
                (replay, rf),
                (pred, pf),
            )
        ]
        _, rules = prior_entry(d, b)
        if (
            r["input"] != gf[f.name]
            or g["input"] != df[f.name]
            or v["draw"] != df[f.name]
            or d["old"] != bf[f.name]
            or v["rules"] != rules
            or r["unseen"] != g["unseen"]
            or r["scores"]["independent"] != g["scores"]["sum"]["independent"]
        ):
            raise ValueError("Unpaired case")
        meta = {
            "source": stamp,
            "input": pf[f.name],
            "direct": rf[f.name],
            "rank": i,
            "unseen": r["unseen"],
            "population": r["population"],
        }
        tasks.append((f, meta, ref, g["scores"]["sum"], g["exact"]["sum"], v))
    rows = []
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, k, v in pool.map(grade_one, tasks):
            rows.append(row)
            files[k] = v
            if len(files) % 25 == 0:
                print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Missing rows")
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "draw", "prior_grade", "replay", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
