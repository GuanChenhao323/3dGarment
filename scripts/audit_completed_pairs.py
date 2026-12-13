"""Reconcile the two grades and compare complete programs to simpler rules on identical drafts."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_completed_pairs import ARMS, policies
from draw_port_stream import checked
from grade_port_stream import RAW
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from score_live_address import cohorts
from seam_fragments import signature
from summarize_visual_mates import interval

METRICS = (
    "t2",
    "strict",
    "verified",
    "exact_verified",
    "over",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def classify(stitches, codes, ops):
    lookup = {pair(*s[:2]): j for j, s in enumerate(stitches)}
    if not len(stitches) == len(lookup) == len(codes):
        raise ValueError("Invalid addresses")
    rows = {}
    for kind in ("gather", "ease"):
        tp = fp = fn = directed = 0
        called = sum(bool(c) and c[0] == kind for c in codes)
        for op in ops:
            j = lookup[pair(*op[1:3])]
            c = codes[j]
            pos = bool(c) and c[0] == kind
            yes = op[0] == kind
            tp += int(pos and yes)
            fp += int(pos and not yes)
            fn += int(not pos and yes)
            directed += int(pos and yes and tuple(stitches[j][c[1]]) == tuple(op[1]))
        rows[kind] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "directed": directed,
            "unmatched_calls": called - tp - fp,
            "ref": tp + fn,
            "called": called,
        }
    return rows


def reconcile(m, p, d, g, r):
    owner = d["owners"][m]
    z = d["entries"][owner]
    codes = p["pair"][m]
    if policies(codes) != z["plans"]:
        raise ValueError("Different program")
    fields = ("raw", "full", "pred", "equal", "fixed")
    scores = {
        k: (r if k in ("raw", "full") else g)["scores"][m + "_" + k] for k in fields
    }
    initial = g["proof"][owner]["initial"]
    trace = r["proof"][m]
    if "reuse" in trace:
        trace = r["proof"][trace["reuse"]]
    if initial != trace["initial"]:
        raise ValueError("Different transfer")
    raw = scores["raw"]
    if any(any(v["raw_" + k] != raw["raw_" + k] for k in RAW) for v in scores.values()):
        raise ValueError("Different draft")
    if (
        not any(c and c[0] == "ease" for c in codes)
        and scores["full"] != scores["pred"]
    ):
        raise ValueError("Projection drift")
    oracle = r["diagnostic"][m]
    if bool(raw["complete"]) != (oracle is not None):
        raise ValueError("Eligibility")
    if raw["valid"]:
        calls = classify(z["free"]["geometry"]["stitches"], codes, initial["ops"])
        a = g["audit"][m]["pred"]
        if (
            any(calls["gather"][k] != a[k] for k in ("tp", "fp", "fn"))
            or a["donor"] != calls["gather"]["directed"]
        ):
            raise ValueError("Different gather labels")
    else:
        calls = classify([], [], [])
    return {
        "values": {k: {j: v[j] for j in METRICS} for k, v in scores.items()},
        "calls": calls,
        "complete": raw["complete"],
        "oracle": int(bool(oracle and oracle["verified"])),
        "matched": raw["matched"],
        "rejected": int(not raw["valid"]),
    }


def report(rows):
    tests = []
    calls = []
    table = []
    for tag, g in cohorts(rows):
        for m in ARMS:
            values = [r[m] for r in g]
            for kind in ("ease", "gather"):
                calls.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "rule": kind,
                        "matched": sum(v["matched"] for v in values),
                        **{
                            k: sum(v["calls"][kind][k] for v in values)
                            for k in values[0]["calls"][kind]
                        },
                    }
                )
            for p in ("raw", "equal", "fixed", "pred", "full"):
                vs = [v["values"][p] for v in values]
                table.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "policy": p,
                        "complete": sum(v["complete"] for v in values),
                        "partial_t2": sum(v["t2"] - v["strict"] for v in vs),
                        **{
                            k: sum(v[k] for v in vs)
                            for k in ("t2", "strict", "verified", "exact_verified")
                        },
                        "oracle_only": sum(
                            v["oracle"] and not v["values"][p]["verified"]
                            for v in values
                        ),
                        "method_only": sum(
                            v["values"][p]["verified"] and not v["oracle"]
                            for v in values
                        ),
                    }
                )
            if len(rows) != 500 or tag not in ("total", "other", "unseen_other"):
                continue
            for b in ("equal", "fixed", "pred"):
                d = np.array(
                    [
                        [
                            (v["values"]["full"][k] - v["values"][b][k])
                            / (1e6 if k.endswith("_ppm") else 1)
                            for k in METRICS
                        ]
                        for v in values
                    ]
                )
                for k, col, ci in zip(METRICS, d.T, interval(d), strict=True):
                    tests.append(effect(tag, m + "_full", m + "_" + b, k, col, ci))
    return {
        "summary.csv": table,
        "calls.csv": calls,
        **({"pairs.csv": tests} if tests else {}),
    }


def run(pred, draw, grade, endpoint, out, first):
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (grade, "grade_completed_pairs"),
        (endpoint, "check_completed_pairs"),
    ]
    meta, files = zip(*(inputs(z, "all", m) for z, m in args), strict=True)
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
                **signature(tuple(m for _, m in args)),
            },
            "inputs": [digest(z / "all/done.json") for z, _ in args],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    sealed = {}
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
            **{m: reconcile(m, p, d, g, r) for m in ARMS},
        }
        record_json(f, row)
        rows.append(row)
        sealed[f.name] = digest(f)
    finish(out, "first" if first else "all", sealed, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "draw", "grade", "endpoint", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
