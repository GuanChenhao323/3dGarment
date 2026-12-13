"""External paired fidelity and same-family displacement control after blind generation."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, METHODS, SAMPLE, N, roster
from draw_port_stream import checked
from measure_external_fronts import coverage, draw, fidelity, reference, train
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact

STRUCTURE = (
    "reference",
    "source_cut",
    "known",
    "jacket",
    "roundtrip",
    "gt_panels",
    "gt_links",
    "beam_panel_count",
    "panel_count",
    "beam_both_counts",
    "both_counts",
    "beam_exact",
    "exact",
)
RESULTS = (
    "ok",
    "rejected",
    "failed",
    "scored",
    "cut",
    "matched",
    "complete",
    "generated_links",
    "gathers",
    "self_over",
)
PAIRS = (
    ("fixed", "post"),
    ("separate", "equal"),
    ("separate", "raw"),
    ("separate", "shift"),
)


def shift(i, n):
    return (i - 1 + N) % n + 1


def one(i, case, rec, known):
    gt, src, error = reference(case)
    features = coverage(gt, rec, known)
    scores = {}
    for k in METHODS:
        q, status, stats = draw(rec, k)
        v = fidelity(q, gt)
        if v["scored"] and v["complete"] > v["f1_ppm"] / 1e6:
            raise ValueError("Complete but imperfect F1")
        scores[k] = {status: 1, **stats, **v}
    return {
        "input": src,
        "error": error,
        "family": case["family"],
        "structure": features,
        "scores": scores,
        "rank": i,
    }


def tables(rows, full):
    arms = METHODS + (("shift",) if full else ())
    totals = []
    structure = []
    comparison = []
    for group in ("all", *FAMILIES):
        sub = [r for r in rows if group == "all" or r["family"] == group]
        n = len(sub)
        prefix = {"support": group, "n": n}
        structure.append(
            {
                **prefix,
                **{k: sum(r["structure"].get(k, 0) for r in sub) for k in STRUCTURE},
            }
        )
        for m in arms:
            seq = [r["scores"][m] for r in sub]
            z = {k: sum(x.get(k, 0) for x in seq) for k in RESULTS}
            if z["ok"] + z["failed"] + z["rejected"] != n:
                raise ValueError("Dropped output")
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                den = z["scored"] if k == "cd_um" else n
                z[k] = round(sum(x[k] for x in seq) / den) if den else ""
            totals.append({**prefix, "method": m, **z})
        if full:
            for a, b in PAIRS:
                for k in ("iou_ppm", "f1_ppm"):
                    d = np.array([r["scores"][a][k] - r["scores"][b][k] for r in sub])
                    comparison.append(
                        {
                            **prefix,
                            "method": a,
                            "control": b,
                            "metric": k,
                            "higher": int((d > 0).sum()),
                            "lower": int((d < 0).sum()),
                            "tied": int((d == 0).sum()),
                            "ppm": round(d.mean()),
                        }
                    )
    return {
        "scores.csv": totals,
        "capacity.csv": structure,
        **({"contrasts.csv": comparison} if full else {}),
    }


def run(data, pred, out, first):
    n = N if first else N * SAMPLE
    part = "first" if first else "all"
    proof = read(pred / "protocol.json")
    stamp = digest(pred / "protocol.json")
    sealed = read(pred / part / "done.json")
    cases = proof["cases"]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or proof["code"] != digest(Path(__file__).with_name("draw_external_fronts.py"))
        or proof["helpers"] != signature(proof["helpers"])
        or stamp != sealed["source"]
        or len(sealed["files"]) != n
        or cases != roster()
    ):
        raise ValueError("Different blind objects")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "pred": stamp,
            "helpers": signature(
                (
                    "measure_external_fronts",
                    "score_anonymous_beam",
                    "stitch_topology",
                    "guard_cut_geometry",
                    "score_coupled_images",
                    "free_boundary_lengths",
                    "score_stitch_program",
                    "anonymous_pattern",
                    "edge_program",
                    "solve_local_seam_graph",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "pattern": digest(Path("sewable/core/pattern.py")),
        },
    )
    if not first:
        pilot = read(out / "first/done.json")
    check = digest(out / "protocol.json")
    known = train(data, proof["paired"])
    files = {}
    rows = []
    for i, case in enumerate(cases[:n], 1):
        r = checked(pred, sealed["files"], i)
        f = f"case_{i:03d}.json"
        if not first and i <= N and digest(out / f) != pilot["files"][f]:
            raise ValueError("Changed pilot")
        if not (out / f).exists():
            x = one(i, case, r, known)
            record_json(
                out / f,
                json.loads(
                    compact({"source": check, "blind": sealed["files"][f], **x})
                ),
            )
        z = read(out / f)
        if z["source"] != check or z["blind"] != sealed["files"][f] or z["rank"] != i:
            raise ValueError("Stale output")
        files[f] = digest(out / f)
        rows.append(z)
        if i % N == 0:
            print(i, flush=True)
    if not first:
        for i, (case, z) in enumerate(zip(cases, rows, strict=True), 1):
            j = shift(i, n)
            if j == i or rows[j - 1]["family"] != z["family"]:
                raise ValueError("Not within family")
            other = checked(pred, sealed["files"], j)
            gt, src, _ = reference(case)
            if z["input"] != src:
                raise ValueError("Changed external reference")
            q, status, stats = draw(other, "separate")
            z["scores"]["shift"] = {status: 1, **stats, **fidelity(q, gt)}
            f = f"shift_{i:03d}.json"
            record_json(
                out / f,
                {
                    "source": check,
                    "target": files[f"case_{i:03d}.json"],
                    "prediction": sealed["files"][f"case_{j:03d}.json"],
                    "stats": z["scores"]["shift"],
                },
            )
            files[f] = digest(out / f)
    finish(out, part, files, tables(rows, not first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
