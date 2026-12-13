"""Score exact validation targets under the production evaluator. Never a model result."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from score_stitch_program import METHODS, assess, reference
from seam_fragments import signature
from trace_sparse_repairs import seam_checks

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def replay(study, refs, out, n):
    d = study / "paired"
    p = read(d / "paired.json")
    source = d / "program.val.jsonl"
    frozen = read(study / "score_validation8/protocol.json")
    helpers = signature(
        ["score_stitch_program", "solve_local_seam_graph", "trace_sparse_repairs"]
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or p["smoke"]
        or p["sizes"] != {"train": 10000, "val": 500}
        or digest(d / "paired.json") != read(study / "verified.json")["paired"]
        or digest(source) != p["val"]["program"]["sha256"]
        or digest(refs) != frozen["reference"]
        or helpers["score_stitch_program"] != frozen["score"]
        or helpers["solve_local_seam_graph"] != frozen["solver"]
        or digest(Path("sewable/eval/sewability.py")) != frozen["transfer"]
    ):
        raise ValueError("Changed development cohort or scorer")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(source),
            "refs": digest(refs),
            "helpers": helpers,
            "script": digest(Path(__file__)),
            "transfer": frozen["transfer"],
            "metrics": digest(Path("sewable/eval/metrics.py")),
        },
    )
    with source.open() as f:
        cases = list(map(json.loads, f))
    wanted = {c["garment_id"] for c in cases}
    with refs.open() as f:
        hits = [r for r in map(json.loads, f) if r["garment_id"] in wanted]
    ref = {r["garment_id"]: r for r in hits}
    if len(cases) != 500 or len(hits) != 500 or set(ref) != wanted or len(ref) != 500:
        raise ValueError("Incomplete reference join")
    for i, c in enumerate(cases, 1):
        r = ref[c["garment_id"]]
        if (
            r["split"] != "val"
            or c["split"] != "val"
            or c["design_id"] != r["design_id"]
            or c["images"] != r["images"]
        ):
            raise ValueError("Reference mismatch")
        if i > n:
            continue
        dest = out / f"target_{i:04d}.json"
        if not dest.exists():
            scores, trace = assess(i, "program", target_of(c), *reference(r))
            record_json(
                dest,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "design": c["design_id"],
                            "scores": scores,
                            "trace": trace,
                        }
                    )
                ),
            )
            if i % 20 == 0:
                print("replayed", i, file=sys.stderr, flush=True)
        x = read(dest)
        if x["rank"] != i or x["design"] != c["design_id"]:
            raise ValueError("Wrong rank")
        yield x


def totals(records, n):
    counts = {m: Counter() for m in METHODS["program"]}
    fields = [
        "n",
        "t2",
        "strict",
        "complete",
        "checked",
        "matched",
        "n_gt",
        "moved",
        "repair",
        "harm",
        "gather_repair",
        "gather_harm",
        "t0_fail",
        "t1_fail",
        "rejected",
        "seam_bad",
        "gather_bad",
        "equal_bad",
        "ease_bad",
        "fixed_designs",
        "harmed_designs",
        "t2_gain",
        "t2_loss",
        "differs_declared",
        "iou_ppm",
        "f1_ppm",
    ]
    for i, x in enumerate(records, 1):
        rows = {r["method"]: r for r in x["scores"]}
        if (
            i != x["rank"]
            or len(x["scores"]) != len(counts)
            or rows.keys() != counts.keys()
            or any(r["arm"] != "program" or r["rank"] != i for r in rows.values())
        ):
            raise ValueError("Incomplete target replay")
        trace = x["trace"]["arms"]
        for m, c in counts.items():
            r = rows[m]
            c["n"] += 1
            c.update({k: r[k] for k in fields if k in r})
            c["rejected"] += r["status"] != "ok"
            c["fixed_designs"] += bool(r["repair"])
            c["harmed_designs"] += bool(r["harm"])
            c["t2_gain"] += r["t2"] > rows["raw"]["t2"]
            c["t2_loss"] += r["t2"] < rows["raw"]["t2"]
            c["iou_ppm"] += r["iou"] * 1e6
            c["f1_ppm"] += r["f1"] * 1e6
            if m not in trace or "report" not in trace[m]:
                continue
            c["differs_declared"] += trace[m]["operations"] != trace.get(
                "declared", {}
            ).get("operations")
            for item in seam_checks(trace[m]["report"]["items"]).values():
                if item["status"] in ("pass", "warn"):
                    continue
                c["seam_bad"] += 1
                c[
                    {
                        "gather_ratio": "gather_bad",
                        "seam_length": "equal_bad",
                        "ease_ratio": "ease_bad",
                    }[item["check"]]
                ] += 1
    for m, c in counts.items():
        if c["n"] != n:
            raise ValueError("Incomplete denominator")
        for key in ("iou_ppm", "f1_ppm"):
            c[key] = round(c[key] / n)
        yield {"method": m, **{k: c[k] for k in fields}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--n", type=int, choices=(8, 500), required=True)
    args = p.parse_args()
    result = list(totals(replay(**vars(args)), args.n))
    w = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(result)
