"""Post hoc attribution of graph gains and boundary losses on the same lists."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import grade_graph_reserve as prior
from sewable.gen.stitch_program import compact

base = prior.base
STUDY = prior.STUDY + "_changes"
GRADE = "05da19c0a90d5705284d79a50fa0de7babdf0fc32d069a48844bb5a1efa69001"
ARMS = ("named", "anonymous", "reserve")
FIELDS = ("graph", "exact", "direction", "amount")
EVENTS = ("gain", "loss", "kept", "miss")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "grade": GRADE,
        "source": prior.protocol(features, paired, refs),
    }


def state(record):
    bits = [record["four_" + m] for m in FIELDS]
    if bits != sorted(bits, reverse=True) or not set(bits) <= {0, 1}:
        raise ValueError("Invalid coverage")
    return sum(bits)


def change(before, after, level):
    if before >= level:
        return "kept" if after >= level else "loss"
    return "gain" if after >= level else "miss"


def rows(features, root, paired, refs, ids):
    ar = prior.src.beam.src.archive
    grades = ar(root, prior.STUDY, prior.protocol(features, paired, refs), GRADE)
    for i in ids:
        a = checked(*grades, i)
        scores = {}
        for m in ("cyclic", *ARMS):
            z = a["scores"][m]
            if any(z["four_" + k] != max(v[k] for v in a["proofs"][m]) for k in FIELDS):
                raise ValueError("Proof mismatch")
            scores[m] = state(z)
        yield {
            "rank": i,
            "input": grades[1][f"case_{i:03d}.json"],
            "novel": a["novel"],
            "scores": scores,
        }


def tables(result):
    summary = []
    for tag, n in (("all", 500), ("novel", 42), ("familiar", 458)):
        part = [
            r["scores"]
            for r in result
            if tag == "all" or (tag == "novel") == bool(r["novel"])
        ]
        if len(part) != n:
            raise ValueError("Wrong subset")
        for m in ARMS:
            bins = Counter()
            for d in part:
                pair = d["cyclic"], d[m]
                for j in range(1, 4):
                    bins[j, change(*pair, j), change(*pair, j + 1)] += 1
            for j in range(1, 4):
                for event in EVENTS:
                    cell = {e: bins[j, event, e] for e in EVENTS}
                    if event == "miss" and cell["miss"] != sum(cell.values()):
                        raise ValueError("Unexpected recovery")
                    if event == "gain" and (cell["kept"] or cell["loss"]):
                        raise ValueError("False gain")
                    if event == "loss" and (cell["kept"] or cell["gain"]):
                        raise ValueError("False loss")
                    summary.append(
                        {
                            "subset": tag,
                            "method": m,
                            "n": n,
                            "stage": FIELDS[j - 1],
                            "event": event,
                            "cases": sum(cell.values()),
                            "next": FIELDS[j],
                            **cell,
                        }
                    )
    return {"graph_reserve_changes.csv": summary}


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
