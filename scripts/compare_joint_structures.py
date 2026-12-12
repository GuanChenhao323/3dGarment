"""Design-paired structural outcomes from frozen validation-only joint fits."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import ARMS

VARIANTS = ("original", "rerank")
CONDITIONS = [(a, v) for a in ARMS for v in VARIANTS]
METRICS = ("panels", "runs", "exact", "roster", "pair_f1")


def compare(scores):
    ref = scores[CONDITIONS[0]]
    n = len(ref)
    if not n or set(scores) != set(CONDITIONS):
        raise ValueError("Missing condition")
    for group in scores.values():
        if len(group) != n:
            raise ValueError("Mismatched size")
        for i, (x, r) in enumerate(zip(group, ref, strict=True), 1):
            if (
                x["rank"] != i
                or any(r[k] != x[k] for k in ("unseen", "target", "supported"))
                or not 0 <= x["exact"] <= x["runs"] <= x["panels"] <= x["valid"] <= 1
                or not 0 <= x["tp"] <= min(x["pred"], x["target"])
                or x["target"] <= 0
            ):
                raise ValueError("Changed denominator or broken structural hierarchy")
            x["pair_f1"] = 2 * x["tp"] / (x["pred"] + x["target"])
    totals = []
    effects = []
    for subset in ("total", "seen", "unseen"):
        ids = [
            i
            for i, x in enumerate(ref)
            if subset == "total" or x["unseen"] == int(subset == "unseen")
        ]
        if not ids:
            continue
        matrices = {}
        for a, v in CONDITIONS:
            group = [scores[a, v][i] for i in ids]
            totals.append(
                {
                    "support": subset,
                    "arm": a,
                    "variant": v,
                    "n": len(group),
                    **{
                        k: sum(x[k] for x in group)
                        for k in (
                            "valid",
                            "search_failed",
                            "pred",
                            "target",
                            "tp",
                            "novel",
                            "roster",
                            "panels",
                            "runs",
                            "exact",
                        )
                    },
                    "pair_f1_ppm": round(np.mean([x["pair_f1"] for x in group]) * 1e6),
                }
            )
            matrices[a, v] = np.array([[x[k] for k in METRICS] for x in group])
        pairs = [(("program", v), ("geometry", v)) for v in VARIANTS] + [
            ((a, "rerank"), (a, "original")) for a in ARMS
        ]
        for (a, v), (b, w) in pairs:
            d = matrices[a, v] - matrices[b, w]
            for key, col, (avg, lo, hi) in zip(METRICS, d.T, interval(d), strict=True):
                effects.append(
                    {
                        "support": subset,
                        "arm": a,
                        "variant": v,
                        "control": b,
                        "baseline": w,
                        "metric": key,
                        "n": len(ids),
                        "higher": int((col > 0).sum()),
                        "lower": int((col < 0).sum()),
                        "tied": int((col == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return totals, effects


def run(study, out):
    scores = {}
    roots = []
    saved = read(study / "geometry/protocol.json")
    for arm, variant in CONDITIONS:
        fit = study / arm
        meta = read(fit / "protocol.json")
        d = fit if variant == "original" else fit / "reranked"
        plans = d / ("decode" if variant == "original" else "graphs")
        cfg = read(plans / "protocol.json")
        archive = read(d / "structure/protocol.json")
        if (
            meta["arm"] != arm
            or meta["pilot"]
            or meta["batches"] != saved["batches"]
            or meta["joint"] != digest(study / "protocol.json")
            or meta["vocabulary"] != saved["vocabulary"]
            or cfg["fit"] != digest(fit / "protocol.json")
            or cfg["graphs"] != digest(plans / "graphs.json")
            or (
                variant == "rerank"
                and cfg["original"] != digest(fit / "decode/protocol.json")
            )
            or archive["plans"] != digest(plans / "protocol.json")
            or archive["code"]
            != digest(Path(__file__).with_name("score_image_incidence.py"))
            or archive["rows"] != digest(d / "structure/rows.csv")
        ):
            raise ValueError("Changed experiment")
        roots.append(digest(d / "structure/protocol.json"))
        data = [
            {k: int(v) for k, v in r.items() if k != "method"}
            for r in rows(d / "structure/rows.csv")
            if r["method"] == "joint"
        ]
        if len(data) != 500 or sum(x["unseen"] for x in data) != 111:
            raise ValueError("Changed population")
        scores[arm, variant] = data
    summary, effects = compare(scores)
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json", {"inputs": roots, "code": digest(Path(__file__))}
    )
    write(out / "summary.csv", summary)
    write(out / "contrasts.csv", effects)
    print("complete", len(summary), len(effects))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
