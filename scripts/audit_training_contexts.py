"""Measure label coverage and role or amount disagreement before training on generated states."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from align_training_contexts import BLOCK
from consensus_contexts import aggregate, agree
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import write
from train_pair_readout import addresses


def oriented(code, swap):
    if code not in range(5) or swap not in (0, 1):
        raise ValueError("Invalid directed class")
    return code if not swap or code == 0 else (code + 1 if code % 2 else code - 1)


def audit(row, labels):
    counts = Counter()
    for j, (k, value) in enumerate(labels):
        k = int(k)
        counts[k, "total"] += 1
        if row["status"] != "ok":
            counts[k, "failed"] += 1
        elif row["same"]:
            counts[k, "same"] += 1
        else:
            counts[k, "eligible"] += 1
    transfer = agree(row)
    if row["status"] != "ok" or row["same"]:
        return counts
    original = {p: (i, s) for p, i, s in row.get("audit", [])}
    for p, i, s in row["pairs"]:
        k = int(labels[i][0])
        counts[k, "candidate"] += 1
        if p not in original:
            counts[k, "unsupported"] += 1
            continue
        j, t = original[p]
        if (i, s) == (j, t):
            counts[k, "accepted"] += 1
            counts[k, "moved"] += int(p != i)
            counts[k, "reversed"] += s
        else:
            counts[k, "conflict"] += 1
            if oriented(k, s) != oriented(int(labels[j][0]), t):
                counts[k, "role_diff"] += 1
            elif abs(float(labels[i][1]) - float(labels[j][1])) > 1e-6:
                counts[k, "amount_diff"] += 1
    if sum(counts[k, "accepted"] for k in range(5)) != len(transfer["pairs"]):
        raise ValueError("Different acceptance")
    return counts


def run(data, alignment, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    src = alignment / ("first.json" if small else "done.json")
    gate = read(src)
    cfg = read(alignment / "protocol.json")
    m = read(data / "protocol.json")
    if (
        gate["source"] != digest(alignment / "protocol.json")
        or cfg["data"] != digest(data / "protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("consensus_contexts.py"))
        or cfg["binding"]
        != digest(Path(__file__).with_name("align_training_contexts.py"))
        or any(m["files"][k] != digest(data / k) for k in ("shapes.npz", "program.npy"))
    ):
        raise ValueError("Unsealed data")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        steps, offsets = z["steps"], z["offsets"]
    labels = np.load(data / "program.npy", allow_pickle=False)
    n = BLOCK if small else 10000
    counts = Counter()
    checks = Counter()
    for start in range(0, n, BLOCK):
        name = f"train_{start:05d}.json"
        block = read(alignment / name)
        if (
            block["source"] != gate["source"]
            or digest(alignment / name) != gate["files"][name]
            or len(block["rows"]) != min(BLOCK, n - start)
        ):
            raise ValueError("Wrong case block")
        checks.update(aggregate(block["rows"]))
        for i, row in enumerate(block["rows"], start):
            a, b = offsets[i : i + 2]
            if row["rank"] != i + 1:
                raise ValueError("Order changed")
            lookup = addresses(steps[a:b, 0].tolist())[:, 2].numpy()
            counts.update(audit(row, labels[a:b][lookup]))
    if dict(checks) != gate["counts"]:
        raise ValueError("Changed selection")
    rows = []
    for name, ids in [
        ("seam_equal", [0]),
        ("ease", [1, 2]),
        ("gather", [3, 4]),
        ("total", range(5)),
    ]:
        values = {
            key: sum(counts[k, key] for k in ids)
            for key in (
                "total",
                "same",
                "failed",
                "eligible",
                "candidate",
                "accepted",
                "moved",
                "reversed",
                "unsupported",
                "conflict",
                "role_diff",
                "amount_diff",
            )
        }
        if (
            values["total"] != values["same"] + values["failed"] + values["eligible"]
            or values["candidate"]
            != values["accepted"] + values["unsupported"] + values["conflict"]
        ):
            raise ValueError("Broken partition")
        rows.append(dict(kind=name, n=n, **values))
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {"code": digest(Path(__file__)), "source": digest(src), "rows": rows},
    )
    write(out / "summary.csv", rows)
    print("complete", n, rows[-1], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "alignment", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
