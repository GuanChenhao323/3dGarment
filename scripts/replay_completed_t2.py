"""Audit E1 native SewCheck and independent-reference T2 on the same development drawings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from replay_t2_sources import verify
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.eval.sewability import run_sewcheck, t2_from_report
from sewable.eval.stats import mcnemar
from sewable.gen.stitch_program import compact

FIELDS = (
    "valid",
    "native",
    "native_spr",
    "transferred",
    "independent",
    "strict",
    "verified",
    "native_only",
    "reference_only",
    "partial",
    "warnings",
    "changed",
)
METHODS = tuple(
    m + "_" + v for m in ARMS for v in ("raw", "equal", "fixed", "pred", "full")
)
TESTS = [
    ("joint_full", "plain_raw"),
    ("joint_full", "joint_raw"),
    ("joint_full", "plain_full"),
] + [(m + "_full", m + "_" + v) for m in ARMS for v in ("equal", "fixed", "pred")]


def replay(d, codes, step, reference, score):
    if not score["valid"]:
        if score["t2"] or score["verified"]:
            raise ValueError("Invalid pass")
        return dict.fromkeys(FIELDS, 0)
    obj = d["geometry"]
    if codes is not None:
        p, ops, err = parse_output(compact({**obj, "relations": codes}), "program")
        if err or len(ops) != len(p.stitches):
            raise ValueError("Invalid native program")
    else:
        p, _, _ = parse_output(compact(obj), "geometry")
        ops = []
    q = restore(p, **step["step"]) if step else p
    if codes is None:
        report, _ = run_sewcheck(q, None)
        if report is None:
            raise ValueError("Missing native check")
        a = int(t2_from_report(report))
        cut = int(report.to_json()["summary"]["T1"]["status"] == "fail")
        warn = 0
    else:
        a, _, cut, warn = verify(q, ops)
    b, _, other, _ = verify(q, reference)
    ind = b * int(bool(reference))
    if not (
        cut == other == score["t1_fail"]
        and ind == score["t2"]
        and len(reference) == score["matched"]
    ):
        raise ValueError("Endpoint disagreement")
    return {
        "valid": 1,
        "native": a,
        "native_spr": a * (1 - cut),
        "transferred": b,
        "independent": ind,
        "strict": score["strict"],
        "verified": score["verified"],
        "native_only": a * (1 - ind),
        "reference_only": ind * (1 - a),
        "partial": ind - score["strict"],
        "warnings": warn,
        "changed": int(a != ind),
    }


def grade_one(task):
    meta, p, d, g, r = task
    result = {}
    for m in ARMS:
        owner = d["owners"][m]
        z = d["entries"][owner]
        tr = r["proof"][m]
        if "reuse" in tr:
            tr = r["proof"][tr["reuse"]]
        before = tr["initial"]
        if before != g["proof"][owner]["initial"]:
            raise ValueError("Changed matches")
        ops = before["ops"] if before else []
        plans = z["plans"]
        for v, k in (
            ("raw", None),
            ("equal", "equal"),
            ("fixed", "program_fixed"),
            ("pred", "program"),
            ("full", "full"),
        ):
            method = m + "_" + v
            score = (r if v in ("raw", "full") else g)["scores"][method]
            if k == "full":
                codes = p["pair"][m]
                step = tr["full"]
            else:
                codes = plans[k] if k and k != "equal" else None
                step = z["solutions"][k] if k else None
            result[method] = replay(z["free"], codes, step, ops, score)
    return {**meta, "values": result}


def report(rows):
    table = []
    tests = []
    for tag, group in cohorts(rows):
        for m in METHODS:
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{k: sum(r["values"][m][k] for r in group) for k in FIELDS},
                }
            )
        if len(rows) != 500 or tag not in ("total", "other", "unseen_other"):
            continue
        for a, b in TESTS:
            cols = ("native", "independent", "strict", "verified")
            lhs = np.array([[r["values"][a][k] for k in cols] for r in group])
            rhs = np.array([[r["values"][b][k] for k in cols] for r in group])
            delta = lhs - rhs
            for k, x, y, z, ci in zip(
                cols, lhs.T, rhs.T, delta.T, interval(delta.astype(float)), strict=True
            ):
                mc = mcnemar(x, y)
                v = effect(tag, a, b, k, z, ci)
                if (
                    v["higher"] != mc["n10"]
                    or v["lower"] != mc["n01"]
                    or v["p_ppm"] != round(1e6 * mc["p_exact"])
                ):
                    raise ValueError("Not paired")
                mantissa, exponent = f"{mc['p_exact']:.7e}".split("e")
                tests.append(
                    {
                        **v,
                        "p_significand": int(mantissa.replace(".", "")),
                        "p_exponent": int(exponent) - 7,
                    }
                )
    return {"summary.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(pred, draw, grade, endpoint, out, first, workers):
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (grade, "grade_completed_pairs"),
        (endpoint, "check_completed_pairs"),
    ]
    part = "first" if first else "all"
    meta, files = zip(*(inputs(z, part, m) for z, m in args), strict=True)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["paths"] != meta[3]["paths"]
        or meta[2]["refs"] != meta[3]["refs"]
    ):
        raise ValueError("Different sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **meta[3]["helpers"],
                **signature(
                    tuple(m for _, m in args)
                    + ("replay_t2_sources", "free_boundary_lengths", "score_joint_runs")
                ),
            },
            "inputs": [digest(z / "protocol.json") for z, _ in args],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    sealed = {}
    tasks = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        p, d, g, r = [checked(z, h, i) for (z, _), h in zip(args, files, strict=True)]
        if not (
            d["input"] == r["base"] == files[0][f.name]
            and g["input"] == r["input"] == files[1][f.name]
            and r["path"] == g["path"]
        ):
            raise ValueError("Changed pairing")
        row = {
            "rank": i,
            "source": stamp,
            "input": [h[f.name] for h in files],
            **{k: g[k] for k in ("population", "novel", "unseen")},
        }
        tasks.append((row, p, d, g, r))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(grade_one, tasks), 1):
            f = out / f"case_{i:03d}.json"
            record_json(f, row)
            rows.append(row)
            sealed[f.name] = digest(f)
            if i % 50 == 0:
                print(i, flush=True)
    finish(out, part, sealed, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "draw", "grade", "endpoint", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
