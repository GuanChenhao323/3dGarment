"""Pair independently generated drawings and check stable-only gating against full replay."""

import argparse
from pathlib import Path

import numpy as np
from check_shared_success import FIELDS
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_shared_lengths import MODES, groups
from summarize_visual_mates import interval, write

EXTRA = (
    "t2",
    "strict",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
    "post_complete",
    "lost",
    "reassigned",
)
FIXED = (
    "valid",
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "exact",
    "no_match",
    "complete",
    "matched",
    "fixed",
    "harmed",
    "over",
    "directed",
)
CHECKS = (
    ("program", "visual_program", "plain", "equal"),
    ("program", "visual_program", "plain", "visual_program"),
    ("program", "equal", "plain", "equal"),
    ("program", "visual_program", "program", "equal"),
    ("plain", "visual_program", "plain", "equal"),
)


def validate_row(initial, gate, replayed=None):
    if sum(initial[k] for k in FIXED[:4]) != 1:
        raise ValueError("Dropped input")
    eligible = int(
        initial["valid"]
        and initial["complete"]
        and not initial["over"]
        and not initial["t1_fail"]
    )
    if (
        eligible != initial["cut_directed"]
        or gate["cut_directed"] != eligible
        or not gate["verified"] <= gate["stable_cut"] <= eligible
    ):
        raise ValueError("Invalid success gate")
    if (
        gate["verified"] != gate["plain"] + gate["non_equal"]
        or gate["gather"] > gate["non_equal"]
        or gate["exact_verified"] != initial["exact"] * gate["verified"]
    ):
        raise ValueError("Inconsistent strata")
    result = {**{k: initial[k] for k in FIXED}, **{k: gate[k] for k in FIELDS}}
    if replayed is not None:
        if any(replayed[k] != initial[k] for k in (*FIXED, "t1_fail") if k != "exact"):
            raise ValueError("Original grading changed")
        if (
            replayed["verified"] != replayed["t2"] * replayed["stable_cut"]
            or replayed["strict"] != replayed["t2"] * replayed["complete"]
            or any(replayed[k] != gate[k] for k in ("verified", "stable_cut"))
        ):
            raise ValueError("Gated and full checks disagree")
        result.update({k: replayed[k] for k in EXTRA})
    return result


def check_protocol(root, script):
    p = read(root / "protocol.json")
    if p["code"] != digest(Path(__file__).with_name(script + ".py")) or p[
        "helpers"
    ] != signature(p["helpers"]):
        raise ValueError("Frozen helper changed")
    return p


def assemble(
    name, root, gate, full, stamp, rank, base, final_stamp=None, gate_stamp=None
):
    if digest(root / name) != stamp:
        raise ValueError("Changed solution")
    rec = read(root / name)
    if rec["source"] != digest(base / name) or rec["rank"] != rank:
        raise ValueError("Mismatched drawing")

    def tied(path, proof):
        if proof is not None and digest(path / name) != proof:
            raise ValueError("Broken seal")
        row = read(path / name)
        if (
            row["rank"] != rank
            or row["source"] != stamp
            or row["unseen"] != rec["unseen"]
        ):
            raise ValueError("Mismatched outcome")
        return row

    g = tied(gate, gate_stamp)
    scored = tied(full, final_stamp)["shared"] if full else None
    return rec["unseen"], {
        m: validate_row(rec[m], g[m], scored[m] if scored else None) for m in MODES
    }


def summarize(rows, arms, full):
    out = []
    diffs = []
    metrics = (
        "valid",
        "exact",
        "complete",
        "directed",
        "stable_cut",
        "verified",
        "exact_verified",
        "non_equal",
        "gather",
        "plain",
    )
    if full:
        metrics += ("t2", "strict", "t1_fail", "iou_ppm", "f1_ppm")
    for tag, g in groups(rows):
        n = len(g)
        for arm in arms:
            for m in MODES:
                total = {k: sum(r[arm][m][k] for r in g) for k in g[0][arm][m]}
                if full:
                    for k in ("iou_ppm", "f1_ppm"):
                        total[k] = round(total[k] / n)
                    total["cd_um"] = (
                        round(total["cd_um"] / total["valid"]) if total["valid"] else ""
                    )
                out.append(dict(support=tag, n=n, arm=arm, method=m, **total))
        for a, m, b, v in CHECKS:
            if a not in arms or b not in arms:
                continue
            delta = np.array(
                [
                    [
                        (r[a][m][k] - r[b][v][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in metrics
                    ]
                    for r in g
                ]
            )
            for k, z, (avg, lo, hi) in zip(
                metrics, delta.T, interval(delta), strict=True
            ):
                diffs.append(
                    {
                        "support": tag,
                        "n": n,
                        "arm": a,
                        "method": m,
                        "control": b,
                        "baseline": v,
                        "metric": k,
                        "higher": int(sum(z > 0)),
                        "lower": int(sum(z < 0)),
                        "tied": int(sum(z == 0)),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return out, diffs


def run(grade, solved, gate, score, baseline, plain, out, stage, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    full = stage != "stable"
    arms = ("program",) if stage == "program" else ("program", "plain")
    cfg = check_protocol(solved, "solve_shared_lengths")
    src = digest(solved / "protocol.json")
    meta = check_protocol(gate, "check_shared_success")
    seal = read(solved / part / "done.json")
    if (
        cfg["grade"] != digest(grade / "protocol.json")
        or meta["source"] != src
        or seal["source"] != src
        or len(seal["files"]) != n
    ):
        raise ValueError("Wrong source")
    if full and check_protocol(score, "score_shared_lengths")["source"] != src:
        raise ValueError("Wrong replay")
    proofs = {}
    if "plain" in arms:
        ctrl = check_protocol(baseline, "score_serial_plain")
        p = check_protocol(plain, "plain_shared_lengths")
        if (
            p["baseline"] != digest(baseline / "protocol.json")
            or ctrl["control"] != cfg["grade"]
            or ctrl["refs"] != meta["refs"]
        ):
            raise ValueError("Different experiments")
        for k in ("solve", "stable", "score") if full else ("solve", "stable"):
            proof = read(plain / k / part / "done.json")
            if (
                proof["source"] != digest(plain / "protocol.json")
                or len(proof["files"]) != n
            ):
                raise ValueError("Unsealed control")
            proofs[k] = proof["files"]
    rows = []
    stamps = {}
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        u, model = assemble(
            name, solved, gate, score if full else None, seal["files"][name], i, grade
        )
        row = {"rank": i, "unseen": u, "program": model}
        stamps[name] = [digest(gate / name)] + ([digest(score / name)] if full else [])
        if "plain" in arms:
            if read(baseline / name)["source"] != digest(grade / name):
                raise ValueError("Wrong pairing")
            other, comparison = assemble(
                name,
                plain / "solve",
                plain / "stable",
                plain / "score" if full else None,
                proofs["solve"][name],
                i,
                baseline,
                proofs["score"][name] if full else None,
                proofs["stable"][name],
            )
            if other != u:
                raise ValueError("Unequal support")
            row["plain"] = comparison
            stamps[name].extend(proofs[k][name] for k in proofs)
        rows.append(row)
    table, effects = summarize(rows, arms, full)
    dest = out / stage / part
    dest.mkdir(exist_ok=True, parents=True)
    record_json(
        dest / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "solved": src,
            "stage": stage,
            "inputs": stamps,
            "rows": rows,
        },
    )
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", effects)
    print("complete", stage, len(rows), len(table), len(effects), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("grade", "solved", "gate", "score", "baseline", "plain", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=("stable", "program", "both"))
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
