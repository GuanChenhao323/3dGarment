"""Compare held scores with independent geometric correspondence and signed order."""

import argparse
import json
import math
from pathlib import Path

from experiments.structure import plan_confidence as pred
from experiments.structure import projected_match_effects as match

old = pred.old
model = pred.model
STUDY = "grade_plan_confidence"
FIELDS = ("t2", "signed_verified", "signed_joint", "t1_fail", "iou_ppm", "f1_ppm")
OUTCOMES = ("both", "order", "predicted", "equal", "given_order")


def sign(high, low):
    n = high + low
    return min(
        1.0, 2 * sum(math.comb(n, k) for k in range(min(high, low) + 1)) / (1 << n)
    )


def measure(mode, metric, pairs):
    key = "both" if metric == "given_order" else metric
    if metric == "given_order":
        pairs = [(a, b) for a, b in pairs if a["order"] and b["order"]]
    diff = [(a, b) for a, b in pairs if a[key] != b[key]]
    hi = sum(a[key] for a, b in diff)
    lo = len(diff) - hi
    return {
        "mode": mode,
        "metric": metric,
        "pairs": len(pairs),
        "high": sum(a[key] for a, b in pairs),
        "low": sum(b[key] for a, b in pairs),
        "high_only": hi,
        "low_only": lo,
        "p": format(sign(hi, lo), ".10f"),
        "sizes": len({tuple(z["size"]) for pair in diff for z in pair}),
        "orders": len({json.dumps(z["key"]) for pair in diff for z in pair}),
    }


def gate(primary, sub):
    h, l = primary["high_only"], primary["low_only"]
    return {
        "enough": int(h + l >= 20),
        "fraction": int(3 * h >= 2 * (h + l) and h + l > 0),
        "test": int(sign(h, l) < 0.05),
        "gathers": int(sub["high_only"] > sub["low_only"]),
    }


def tables(rows, assignment):
    results = []
    effects = []
    for mode in pred.MODES:
        groups = {"high": [], "low": [], "unpaired": []}
        pairs = []
        ids = assignment[mode]
        for i, (r, j) in enumerate(zip(rows, ids, strict=True), 1):
            if j is None:
                if r["size"][2] or not mode.startswith("gather_"):
                    raise ValueError("Lost design")
                continue
            if j == 0:
                groups["unpaired"].append(r)
            elif j > 0:
                lo = rows[j - 1]
                if (
                    ids[j - 1] != -i
                    or r["score"] <= lo["score"]
                    or (mode.endswith("size") and r["size"] != lo["size"])
                ):
                    raise ValueError("Invalid pair")
                pairs.append((r, lo))
                groups["high"].append(r)
                groups["low"].append(lo)
        if sum(map(len, groups.values())) != sum(j is not None for j in ids):
            raise ValueError("Missing group")
        results.extend(measure(mode, k, pairs) for k in OUTCOMES)
        if mode.endswith("size"):
            for label, seq in groups.items():
                for k in FIELDS:
                    a = [v["scores"]["predicted"][k] for v in seq]
                    b = [v["scores"]["equal"][k] for v in seq]
                    changes = [x - y for x, y in zip(a, b, strict=True)]
                    effects.append(
                        {
                            "mode": mode,
                            "group": label,
                            "metric": k,
                            "n": len(seq),
                            "predicted_sum": sum(a),
                            "equal_sum": sum(b),
                            "higher": sum(d > 0 for d in changes),
                            "lower": sum(d < 0 for d in changes),
                            "difference": sum(changes),
                        }
                    )
    index = {(v["mode"], v["metric"]): v for v in results}
    checks = gate(index["size", "both"], index["gather_size", "both"])
    checks["study"] = int(all(checks.values()))
    return {
        "plan_confidence_scores.csv": results,
        "plan_confidence_effects.csv": effects,
        "plan_confidence_gate.csv": [checks],
    }


def run(root, receipt, published):
    old.private(root)
    folder = root / pred.STUDY
    pairing = old.read(folder / "pairs.json")
    tag = old.read(folder / "protocol.json")
    if (
        old.digest(folder / "pairs.json") != receipt
        or tag["code"] != old.digest(Path(pred.__file__))
        or tag["spec"] != old.digest(pred.SPEC)
    ):
        raise ValueError("Blind pairings changed")
    idx = old.bind(folder, pairing["source"])
    blind = [old.checked(folder, idx, i) for i in range(1, 501)]
    for m in pred.MODES:
        agreed = pred.match(blind, m)
        if [agreed.get(i) for i in range(1, 501)] != pairing["pairs"][m]:
            raise ValueError("Pairs changed")
    parent = root / match.grade.STUDY
    ref = old.bind(parent, match.RECEIPT)
    reader = root / pred.feed.src.STUDY
    ridx = old.bind(reader, pred.feed.ARCHIVE)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": tag["spec"],
        "receipt": receipt,
        "grade": match.RECEIPT,
        "helpers": [old.digest(Path(m.__file__)) for m in (model, old, pred)],
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    rows = []
    for i, r in enumerate(blind, 1):
        key = f"case_{i:03d}.json"
        g = old.checked(parent, ref, i)
        e = old.checked(reader, ridx, i)
        if r["input"][2] != ridx[key] or g["input"][2] != e["input"][1]:
            raise ValueError("Different drawing")
        flags = {k: g["scores"][k]["complete"] for k in ("predicted", "equal")}
        rows.append(
            {
                "rank": i,
                "input": [idx[key], ref[key]],
                "score": r["score"],
                "size": r["size"],
                "key": g["key"],
                "order": g["eligible"],
                "scores": {a: {k: g["scores"][a][k] for k in FIELDS} for a in flags},
                "both": int(all(flags.values())),
                **flags,
            }
        )
        if i == 8:
            model.save(out, "first", rows, published)
    if [sum(r[k] for r in rows) for k in ("order", "both", "predicted", "equal")] != [
        301,
        178,
        184,
        186,
    ]:
        raise ValueError("Different outcomes")
    model.save(out, "all", rows, published, tables(rows, pairing["pairs"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
