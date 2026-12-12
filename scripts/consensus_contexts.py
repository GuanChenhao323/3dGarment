"""Require agreement of two geometric endpoint maps for every changed training context."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from align_training_contexts import BLOCK, case, tally
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone, helpers


def agree(row):
    result = dict(row)
    candidates = result.pop("pairs")
    reference = result.pop("audit", [])
    result["pairs"] = []
    if row["status"] != "ok":
        if candidates or reference:
            raise ValueError("Rejected drawing has labels")
        return result
    for pairs in (candidates, reference):
        if len({j for j, _, _ in pairs}) != len(pairs) or len(
            {t for _, t, _ in pairs}
        ) != len(pairs):
            raise ValueError("Duplicate address")
    if not row["same"] and candidates:
        allowed = {tuple(x) for x in reference}
        result["pairs"] = [x for x in candidates if tuple(x) in allowed]
    return result


def aggregate(rows):
    t = tally(rows)
    selected = [agree(r)["pairs"] for r in rows]
    t["used"] = sum(map(len, selected))
    t["designs"] = sum(bool(v) for v in selected)
    t["swapped"] = sum(s for v in selected for _, _, s in v)
    t["moved"] = sum(i != j for v in selected for i, j, _ in v)
    if t["used"] != t["changed_confirmed"] or t["changed"] != t["changed_audited"]:
        raise ValueError("Unverified transfer")
    return t


def validate_pilot(pilot, data, plain, cfg):
    c = read(pilot / "protocol.json")
    gate = read(pilot / "first.json")
    name = "train_00000.json"
    if (
        gate["source"] != digest(pilot / "protocol.json")
        or c["training"] != cfg
        or c["helpers"] != helpers()
        or c["dependencies"] != signature(c["dependencies"])
        or c["source"] != digest(plain / "done.json")
        or c["code"] != digest(Path(__file__).with_name("align_training_contexts.py"))
        or c["data"] != digest(data / "protocol.json")
        or c["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or gate["files"] != {name: digest(pilot / name)}
    ):
        raise ValueError("Different audit")
    sample = read(pilot / name)
    if (
        sample["source"] != gate["source"]
        or tally(sample["rows"]) != gate["counts"]
        or gate["counts"]["changed_confirmed"] < 100
    ):
        raise ValueError("Unexpected audit disposition")
    return sample["rows"]


def run(features, data, serial, plain, pilot, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    meta = read(data / "protocol.json")
    if (
        cfg["pilot"]
        or len(x) != 10000
        or digest(data / "shapes.npz") != meta["files"]["shapes.npz"]
    ):
        raise ValueError("Wrong inputs")
    sample = validate_pilot(pilot, data, plain, cfg)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        steps, values, offsets = (z[k] for k in ("steps", "values", "offsets"))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "audit": digest(pilot / "first.json"),
            "config": digest(pilot / "protocol.json"),
            "training": cfg,
            "source": digest(plain / "done.json"),
            "block": BLOCK,
            "data": digest(data / "protocol.json"),
            "helpers": helpers(),
            "binding": digest(Path(__file__).with_name("align_training_contexts.py")),
            "metrics": digest(Path("sewable/eval/metrics.py")),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    total = Counter()
    for start in range(0, BLOCK if first else len(x), BLOCK):
        name = f"train_{start:05d}.json"
        dest = out / name
        end = min(len(x), start + BLOCK)
        if not dest.exists():
            if start == 0:
                rows = sample
            else:
                paths = net.propose(x[start:end], True)
                rows = []
                for i, path in enumerate(paths, start):
                    a, b = offsets[i : i + 2]
                    row = case(
                        net, x[i : i + 1], path, i + 1, steps[a:b], values[a:b], False
                    )
                    if row["pairs"] and not row["same"]:
                        # Exact evaluator matching only where an actual replacement is proposed.
                        row2 = case(
                            net,
                            x[i : i + 1],
                            path,
                            i + 1,
                            steps[a:b],
                            values[a:b],
                            True,
                        )
                        if row2["pairs"] != row["pairs"]:
                            raise ValueError("Inconsistent drawing")
                        row = row2
                    rows.append(row)
            record_json(dest, {"source": stamp, "rows": rows})
        block = read(dest)
        rows = block["rows"]
        if (
            block["source"] != stamp
            or [r["rank"] for r in rows] != list(range(start + 1, end + 1))
            or (not start and rows != sample)
        ):
            raise ValueError("Changed record")
        files[name] = digest(dest)
        counts = aggregate(rows)
        total.update(counts)
        if (
            start == 0
            and not first
            and read(out / "first.json")
            != {
                "source": stamp,
                "files": files,
                "counts": dict(total),
            }
        ):
            raise ValueError("Pilot changed")
        print(end, total["used"], total["designs"], flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files, "counts": dict(total)},
    )
    print("complete", dict(total), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "pilot", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
