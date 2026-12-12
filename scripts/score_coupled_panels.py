"""Evaluate changed drawings against named independent seams. Compare fixed label sources."""

import argparse
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from generate_coupled_panels import ARMS, programs
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from score_given_incidence import bad
from score_given_incidence import key as seam_key
from score_stitch_program import ERRORS, parse_output, reference
from seam_reach import impossible
from solve_local_seam_graph import solve_local
from stitch_topology import decoded
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact


def case(i, raw, candidates, prop, base, ref):
    gt = reference(ref)[0]
    g = raw["geometry"]
    p0 = parse_output(compact(g), "geometry")[0]
    plans = programs(g, prop)
    truth = base["trace"]["declarations"]
    plans["declared"] = truth
    # The frozen endpoint replay orders by unordered address, including equalities.
    plans["equal"].sort(key=seam_key)
    before = set(base["trace"]["direct"])
    if before != bad(p0, truth) or decoded(gt) != decoded(p0):
        raise ValueError("Reference changed")
    table = []
    trace = {}
    for mode in ("independent", "coupled"):
        for m in ARMS:
            a = plans[m]
            variant = candidates["variants"][m]
            obj = g if mode == "independent" else variant["geometry"]
            row = {
                "rank": i,
                "mode": mode,
                "method": m,
                "n_seams": len(truth),
                **dict.fromkeys(
                    (
                        "valid",
                        "rejected",
                        "failed",
                        "before",
                        "blocked",
                        "ceiling",
                        "draft_pass",
                        "after",
                        "pass_all",
                        "cut_pass",
                        "t1_fail",
                        "fixed",
                        "harmed",
                        "drawing_max",
                        "solve_max_um",
                        "mean_vertex_um",
                        "motion_um",
                    ),
                    0,
                ),
            }
            table.append(row)
            key = mode + "_" + m
            try:
                p = parse_output(compact(obj), "geometry")[0]
            except ERRORS as exc:
                row["rejected"] = 1
                trace[key] = {"error": str(exc)}
                continue
            if decoded(p) != decoded(p0):
                raise ValueError("Topology changed")
            shift = max(
                float(abs(v.vertices - p0.panels[k].vertices).sum(1).max())
                for k, v in p.panels.items()
            )
            if (
                shift != (0 if mode == "independent" else variant["drawing_l1"])
                or shift > 42
            ):
                raise ValueError("Drawing movement")
            first = bad(p, truth)
            locked = impossible(p, truth)
            row.update(
                before=len(first),
                blocked=len(locked),
                ceiling=int(not locked),
                draft_pass=int(not first),
                drawing_max=int(shift),
            )
            try:
                q = solve_local(p, a)
            except (
                ValueError,
                ArithmeticError,
                RuntimeError,
                np.linalg.LinAlgError,
            ) as exc:
                trace[key] = {"error": str(exc)}
                row["failed"] = 1
                continue
            maxmove = max(
                float(abs(v.vertices - p.panels[k].vertices).sum(1).max())
                for k, v in q.panels.items()
            )
            last = bad(q, truth)
            if maxmove > 10.00001 or decoded(p) != decoded(q) or not locked <= last:
                raise ValueError("Inconsistent geometry")
            t1 = int(bool(failures(q)))
            vertices = {
                k: v.vertices.tolist()
                for k, v in q.panels.items()
                if not np.array_equal(v.vertices, p.panels[k].vertices)
            }
            if mode == "independent":
                previous = base["trace"][m + "_result"]
                if (
                    previous["vertices"] != vertices
                    or previous["bad"] != sorted(last)
                    or first != before
                    or set(base["trace"]["locked"]) != locked
                ):
                    raise ValueError("Cannot replay original")

            def mean_error(reference, q=q):
                return round(
                    1000
                    * np.mean(
                        np.concatenate(
                            [
                                np.linalg.norm(
                                    v.vertices - reference.panels[k].vertices, axis=1
                                )
                                for k, v in q.panels.items()
                            ]
                        )
                    )
                )

            row.update(
                valid=1,
                after=len(last),
                pass_all=int(not last),
                cut_pass=int(not last and not t1),
                t1_fail=t1,
                fixed=len(first - last),
                harmed=len(last - first),
                solve_max_um=round(1000 * maxmove),
                mean_vertex_um=mean_error(gt),
                motion_um=mean_error(p0),
            )
            trace[key] = {
                "before": sorted(first),
                "blocked": sorted(locked),
                "after": sorted(last),
                "vertices": vertices,
            }
    return table, trace


def run(paired, refs, study, grading, panels, out, pilot):
    manifest = read(panels / "protocol.json")
    cfg = read(paired / "paired.json")
    source = paired / "geometry.val.jsonl"
    if (
        digest(refs) != cfg["val"]["source_sha256"]
        or digest(source) != cfg["val"]["geometry"]["sha256"]
        or manifest["rules"] != digest(study / "rules/protocol.json")
        or manifest["grading"] != digest(grading / "cases.csv")
        or read(study / "rules/protocol.json")["rules"]
        != digest(study / "rules/rules.json")
        or read(study / "draw/protocol.json")["predictions"]
        != digest(study / "draw/predictions.json")
    ):
        raise ValueError("Wrong cohort")
    ranks = manifest["ranks"]
    if len(set(ranks)) != 111 or ranks != sorted(ranks):
        raise ValueError("Wrong size")
    ranks = ranks[:4] if pilot else ranks
    cases = list(records(source))
    ids = {cases[i - 1]["garment_id"] for i in ranks}
    lookup = {x["garment_id"]: x for x in records(refs) if x["garment_id"] in ids}
    if len(lookup) != len(ranks):
        raise ValueError("Wrong references")
    proposals = read(study / "rules/rules.json")
    inputs = read(study / "draw/predictions.json")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "draw": digest(panels / "protocol.json"),
            "refs": cfg["val"]["source_sha256"],
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
        },
    )
    saved = []
    for pos, i in enumerate(ranks, 1):
        name = f"case_{i:03d}.json"
        path = out / name
        base = read(grading / name)
        cand = read(panels / name)
        r = cases[i - 1]
        ref = lookup[r["garment_id"]]
        if (
            not base["meta"]["unseen"]
            or not i
            == base["meta"]["rank"]
            == cand["rank"]
            == inputs[i - 1]["rank"]
            == proposals[i - 1]["rank"]
            or ref["split"] != "val"
            or any(r[k] != ref[k] for k in ("images", "design_id"))
        ):
            raise ValueError("Inconsistent design")
        h = digest(panels / name)
        if not path.exists():
            block, trace = case(i, inputs[i - 1], cand, proposals[i - 1], base, ref)
            record_json(path, {"rows": block, "trace": trace, "source": h})
        value = read(path)
        if value["source"] != h or len(value["rows"]) != 8:
            raise ValueError("Corrupt results")
        saved.extend(value["rows"])
        if pos % 10 == 0:
            print(pos, flush=True)
    write(out / ("pilot.csv" if pilot else "scores.csv"), saved)
    print("complete", len(saved))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "refs", "study", "grading", "panels", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
