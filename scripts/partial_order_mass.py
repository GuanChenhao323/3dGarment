"""Sum the probability mass of distinct observed serializations of one plan."""

import argparse
import math
from pathlib import Path

from contact_vocabulary import contacts
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from rank_contact_sets import POOLS, candidates, input_record
from rank_order_replays import orders
from score_anonymous_beam import shape
from score_contact_continuations import score
from seam_fragments import signature


def mass(item, raw):
    tokens = item["actions"]
    native, alt = raw
    n = len(tokens)
    scores = {tuple(tokens): item["logp"]}
    if abs(native[0] - item["logp"] / n) > 1e-4:
        raise ValueError("Native mismatch")
    for t, v in zip(orders(tokens), alt, strict=True):
        if len(t) != n or abs(scores.setdefault(tuple(t), n * v[0]) / n - v[0]) > 1e-4:
            raise ValueError("Changed repeated sequence")
    high = max(scores.values())
    return {
        "n": len(scores),
        "value": (
            high + math.log(math.fsum(math.exp(x - high) for x in scores.values()))
        )
        / n,
    }


def select(p, r):
    result = {}
    for k, seq in candidates(p).items():
        values = [
            mass(item, z) for item, z in zip(seq, r["pools"][k]["raw"], strict=True)
        ]
        j = max(
            range(len(seq)),
            key=lambda i: (values[i]["value"], seq[i]["logp"] / len(seq[i]["actions"])),
            default=None,
        )
        result[k] = {"index": j, "values": values}
    return result


def grade(audit, previous, inputs):
    src = read(audit / "all/done.json")
    old = read(previous / "all/done.json")
    protocol = read(previous / "protocol.json")
    if protocol["inputs"][0] != digest(audit / "all/done.json") or old[
        "source"
    ] != digest(previous / "protocol.json"):
        raise ValueError("Different scoring inputs")
    rows = []
    for p, plan in inputs:
        i = plan["rank"]
        prior = checked(previous, old["files"], i)
        t = input_record(audit, src, f"internal_{i:03d}.json", i, "internal")
        if prior["input"] != plan["input"]:
            raise ValueError("Different candidate")
        g = shape([x[0] for x in t["steps"]])
        target = {k for k, _ in contacts(g)}
        for k, seq in candidates(p).items():
            j = plan["choices"][k]["index"]
            result = score(g, target, None if j is None else seq[j]["actions"])
            rows.append((k, prior[k]["mean"], j, result))
    table = []
    for k in POOLS:
        subset = [(a, j, v) for arm, a, j, v in rows if arm == k]
        table.append(
            {
                "support": "all",
                "pool": k,
                "method": "mass",
                "n": len(subset),
                "valid": sum(v["valid"] for a, j, v in subset),
                "changed": sum(a["index"] != j for a, j, v in subset),
                "exact": sum(v["exact"] for a, j, v in subset),
                "gain": sum(v["exact"] > a["exact"] for a, j, v in subset),
                "loss": sum(v["exact"] < a["exact"] for a, j, v in subset),
                "f1_ppm": round(sum(v["f1_ppm"] for a, j, v in subset) / len(subset)),
            }
        )
    return table


def run(full, rank, audit, previous, out, first):
    a, b = [read(d / "all/done.json") for d in (full, rank)]
    meta = read(rank / "protocol.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta["full"] == digest(full / "all/done.json")
        and meta["helpers"] == signature(meta["helpers"])
        and meta["code"] == digest(Path(__file__).with_name("rank_order_replays.py"))
        and b["source"] == digest(rank / "protocol.json")
    ):
        raise ValueError("Changed replay")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": [
                digest(d / "all/done.json") for d in (full, rank, audit, previous)
            ],
            "helpers": signature(
                (
                    "rank_order_replays",
                    "score_contact_continuations",
                    "rank_contact_sets",
                    "train_contact_order",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    files = {}
    inputs = []
    for i in range(1, 1 + (8 if first else SIZE)):
        name = f"case_{i:03d}.json"
        f = f"internal_{i:03d}.json"
        p = input_record(full, a, f, i, "internal")
        r = checked(rank, b["files"], i)
        if r["input"] != a["files"][f]:
            raise ValueError("Unpaired inputs")
        v = {
            "source": stamp,
            "rank": i,
            "input": b["files"][name],
            "choices": select(p, r),
        }
        if not first and i <= 8:
            if checked(out, pilot["files"], i) != v:
                raise ValueError("Changed choice")
        else:
            record_json(out / name, v)
        files[name] = digest(out / name)
        inputs.append((p, v))
    part = "first" if first else "all"
    record_json(out / (part + "_selection.json"), {"source": stamp, "inputs": files})
    finish(out, part, files, {"mass.csv": grade(audit, previous, inputs)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("full", "rank", "audit", "previous", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
