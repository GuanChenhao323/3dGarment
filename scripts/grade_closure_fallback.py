"""Join sealed no-reference fallback decisions to the original evaluations."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_program_peers import archive
from predict_edge_balance import METHODS
from predict_stitch_program import digest
from program_balance_tables import pass_gate
from seam_fragments import signature
from select_closure_fallback import CLOSED, PLAN, choose
from trace_balance_closure import SCORED

PICKED = "21f367efff0b0127f8ea852828dba649eeccb5b55df3ab891cb03047254e74a6"
POLICIES = ("cut_only", "strict")
COUNTS = (
    "generation_rejected",
    "past_ten",
    "motion_um",
    "t2",
    "cut",
    "matched",
    "hit",
    "clean",
    "joint",
    "iou_ppm",
    "f1_ppm",
)
REASONS = ("spike", "self_intersection", "degenerate_edge")


def join(flags, r):
    stats = r["stats"]
    base = stats["raw"]
    if bool(flags) == bool(base["generation_rejected"]):
        raise ValueError("Rejected status changed")
    result = {k: {} for k in POLICIES}
    cuts = {}
    for m in METHODS:
        s = stats[m]
        if flags:
            z = flags[m]
            if (
                not s["ok"]
                or int(bool(z["failed"])) != s["cut"]
                or z["own"] != s["own"]
                or not set(z["failed"]) <= set(r["proofs"][m]["failed"])
            ):
                raise ValueError("Cannot reproduce local flags")
            if m != "raw" and any(
                z[k] != v for k, v in choose(flags["raw"], z).items()
            ):
                raise ValueError("Choice drift")
        new = int(s["cut"] and not base["cut"])
        cuts[m] = {
            "new": new,
            "repaired": int(base["cut"] and not s["cut"]),
            **{k: int(new and k in flags[m]["failed"]) for k in REASONS},
        }
        for k in POLICIES:
            swap = int(bool(flags) and flags[m][k])
            t = s if swap else base
            if t["cut"] > base["cut"] or (m == "raw" and swap):
                raise ValueError("Unsafe decision")
            d = {"swaps": swap, **{f: t[f] for f in COUNTS}}
            for key in ("clean", "joint", "t2"):
                d[key + "_gain"] = int(t[key] > base[key])
                d[key + "_loss"] = int(t[key] < base[key])
            result[k][m] = d
    return {"arms": result, "construction": cuts}


def total(rows):
    return {k: sum(r[k] for r in rows) for k in sorted(rows[0])}


def advance(a, by):
    return int(
        pass_gate(a, by)
        and a["joint"] > max(by[m]["joint"] for m in ("raw", "procedure"))
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing design")
    cuts = [
        {"method": m, **total([r["construction"][m] for r in rows])} for m in METHODS
    ]
    scores = []
    for k in POLICIES:
        by = {
            m: {
                "policy": k,
                "method": m,
                "n": 500,
                **total([r["arms"][k][m] for r in rows]),
            }
            for m in METHODS
        }
        scores.extend(by.values())
        if (
            by["raw"]["clean"] != 58
            or by["raw"]["joint"] != 50
            or any(x["generation_rejected"] != 32 for x in by.values())
        ):
            raise ValueError("Different baseline")
    gate = [{"method": m, "advance": advance(by[m], by)} for m in ("emitted", "direct")]
    return {
        "closure_fallback_scores.csv": scores,
        "closure_fallback_cuts.csv": cuts,
        "closure_fallback_gate.csv": gate,
    }


def run(root, first, published):
    c = root / "edge_balance/closure"
    src = c / "fallback"
    a, idx = inputs(src, "all", "select_closure_fallback")
    b, sc = inputs(c / "grade", "all", "score_program_balance")
    if (
        digest(src / "all/done.json") != PICKED
        or digest(c / "grade/all/done.json") != SCORED
        or a["pred"] != CLOSED
        or b["pred"] != CLOSED
        or a["plan"] != digest(PLAN)
    ):
        raise ValueError("Different drawings or protocol")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "picked": PICKED,
        "scores": SCORED,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                (
                    "select_closure_fallback",
                    "trace_balance_closure",
                    "program_balance_tables",
                )
            ),
        },
    }
    out = src / "grade"

    def evaluate(i, name):
        q = checked(src, idx, i)
        r = checked(c / "grade", sc, i)
        if q["input"] != r["input"][2]:
            raise ValueError("Drawing mismatch")
        return {"input": [idx[name], sc[name]], **join(q["flags"], r)}

    if published:
        prev, ff = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed inputs")
        rows = []
        for i in range(1, 501):
            rec = checked(out, ff, i)
            if evaluate(i, f"case_{i:03d}.json") != {
                k: v for k, v in rec.items() if k not in ("source", "rank")
            }:
                raise ValueError("Changed result")
            rows.append(rec)
        if any(
            render(v) != p.read_bytes()
            for k, v in tables(rows).items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed table")
        print("Verified fallback decisions and scores")
        return
    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
