"""Compare cut-length sets at a fixed independent receiver on the recorded type misses."""

import argparse
import json
import math
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import describe_order_errors as desc
from experiments.structure import evaluate_walk as base
from experiments.structure.order_command_distance import PRED, annotated, core, index
from sewable.gen.stitch_program import compact

SPEC = Path("docs/order-command-ranges.md")


def bounds(mark):
    kind, donor, value, _ = mark
    if kind == "seam_equal":
        return (1.0, 1.0)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Bad coefficient")
    if kind == "ease":
        lo, hi = 1.0, 1.0 + value
    elif kind == "gather" and value >= 1.0:
        lo = hi = value
    else:
        raise ValueError("Unexpected operation")
    return (lo, hi) if donor else (1 / hi, 1 / lo)


def discrepancy(ref, pred):
    r = ref[3]
    if not ref[1] or not (math.isfinite(r) and r > 0):
        raise ValueError("First operand must be the independent source side")
    a, b = bounds(ref)
    c, d = bounds(pred)
    return {
        "gap": r * max(0.0, a - d, c - b),
        "hausdorff": r * max(abs(a - c), abs(b - d)),
        "upper": r * abs(b - d),
    }


def compare(z, record, target):
    desc.describe(z, record, target)
    item = record["outputs"][z["mode"]]["items"][z["index"]]["plan"]
    marks = [core.policy(item, k)[1] for k in core.READERS]
    mapping = {tuple(x): tuple(y) for x, y in z["map"]}
    rows = []
    for key in z["bad"]:
        x = tuple(key)
        if not target[1][mapping[x]][2][1]:
            x = marks[0][x][0]
        ref = target[1][mapping[x]][2]
        distances = [discrepancy(ref, v[x][2]) for v in marks]
        best = {k: min(a[k] for a in distances) for k in distances[0]}
        if not 0 <= best["gap"] <= best["upper"] <= best["hausdorff"]:
            raise ValueError("Distance order")
        rows.append({"source": x, "kind": ref[0], "by_reader": distances, "best": best})
    return rows


def stream(root, paired, refs, ids):
    folder = root / "order_command_distance"
    pred = root / "degree_coverage/predict"
    files = index(folder, desc.SEALED)
    drawings = index(pred, PRED)
    cfg = read(folder / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or cfg["pred"] != PRED
    ):
        raise ValueError("Changed drawings")
    truth = cohort(paired, refs)
    for i in ids:
        row = checked(folder, files, i)
        values = []
        if row["results"]:
            ref = truth[i - 1]
            target = annotated(
                structure(json.loads(ref["geometry_text"])),
                truth=expected(*reference(ref)),
            )
            values = compare(
                row["results"]["switch"]["kind"], checked(pred, drawings, i), target
            )
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "hits": int(bool(row["results"])),
            "novel": row["novel"],
            "unseen": row["unseen"],
            "values": values,
        }


def tables(rows):
    totals = []
    gate = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Cohort")
        for k in ("all", *desc.KINDS):
            v = [
                s["best"]
                for r in sub
                for s in r["values"]
                if k == "all" or k == s["kind"]
            ]
            rec = {
                "support": tag,
                "n": n,
                "matched": sum(r["hits"] for r in sub),
                "kind": k,
                "errors": len(v),
                "overlap": sum(x["gap"] == 0 for x in v),
            }
            for threshold in (1, 3, 10):
                for metric in ("gap", "upper", "hausdorff"):
                    rec[metric + str(threshold)] = sum(
                        x[metric] <= threshold for x in v
                    )
            totals.append(rec)
            if tag == "novel" and k == "all":
                if len(v) != 97:
                    raise ValueError("Miss count")
                gate.append({"convention": int(rec["hausdorff3"] * 2 >= len(v))})
    return {"orderrange_counts.csv": totals, "orderrange_gate.csv": gate}


def run(root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid mode")
    out = root / "order_ranges_v2"
    out.mkdir(parents=True, exist_ok=True)
    part = "first" if first else "all"
    ids = range(1, 9) if first else range(1, 501)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "pred": PRED,
        "distance": desc.SEALED,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "implementation": [digest(Path(m.__file__)) for m in (base, core, desc)],
        "helpers": signature(
            (
                "score_coupled_images",
                "stitch_topology",
                "draw_port_stream",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream(root, paired, refs, ids), strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 100 == 0:
            print(j, flush=True)
        if published or not first and j in range(1, 9):
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
