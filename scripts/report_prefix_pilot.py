"""Recompute pilot totals from scored rows and audit identical arms and raw prefixes."""

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

from predict_stitch_program import collect, digest, read
from score_stitch_program import METHODS, summarize
from stitch_prefix import Prefix

from sewable.gen.stitch_program import ARMS, compact


def regrade(folder):
    rows = []
    with (folder / "scores.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k in ("arm", "method", "status"):
                    continue
                if not v:
                    row[k] = None
                elif k in ("iou", "f1", "cd_mm", "max_l1_mm"):
                    row[k] = float(v)
                else:
                    row[k] = int(v)
            rows.append(row)
    result = summarize(rows, 8)
    if result != read(folder / "summary.json"):
        raise ValueError("Score totals changed")
    return result, rows


def compare(study, trial):
    base = study / "validation8"
    old = study / "score_validation8"
    manifest = read(base / "inputs.json")
    if (
        manifest["split"] != "val"
        or len(manifest["cases"]) != 8
        or digest(base / "inputs.json") != digest(trial / "pred/inputs.json")
    ):
        raise ValueError("Changed inputs")
    rows = []
    prev = read(old / "protocol.json")
    for method, pred, grade in (
        ("free", base, old),
        ("prefix", trial / "pred", trial / "grade"),
    ):
        g = read(grade / "protocol.json")
        if any(g[k] != prev[k] for k in ("reference", "score", "transfer", "solver")):
            raise ValueError("Changed evaluator")
        summary, cases = regrade(grade)
        for j, arm in enumerate(ARMS):
            protocol, texts = collect(pred, arm, manifest)
            if (
                any(v != protocol.get(k) for k, v in prev[arm].items() if k != "script")
                or g[arm] != protocol
            ):
                raise ValueError("Different generation conditions")
            if hashlib.sha256(compact(texts).encode()).hexdigest() != g["texts"][j]:
                raise ValueError("Different generations")
            counts = Counter()
            for i, text in enumerate(texts):
                data = read(pred / arm / f"batch_{2 * (i // 2) + 1:04d}.json")
                node = Prefix(arm)
                raw = data["raw"][i % 2] if method == "prefix" else text
                ok = node.feed(raw)
                counts["syntax"] += int(ok and node.done)
                if method == "prefix":
                    diag = data["diagnostics"][i % 2]
                    if (
                        not ok
                        or node.done != diag["complete"]
                        or node.phase != diag["phase"]
                        or text != (raw if node.done else "")
                    ):
                        raise ValueError("Invalid trace")
                    counts["dead"] += int(diag["dead_end"])
                    counts["capped"] += int(not node.done and not diag["dead_end"])
                    counts["changed"] += int(bool(diag["changes"]))
                    counts["forced"] += sum(diag["changes"].values())
                    counts["tokens"] += diag["tokens"]
                    if (
                        not node.done
                        and not diag["dead_end"]
                        and diag["tokens"] != manifest["max_new_tokens"]
                    ):
                        raise ValueError("Unexpected early termination")
            for k in METHODS[arm]:
                z = summary[arm + "_" + k]
                if z["n"] != 8 or sum(z["status"].values()) != 8:
                    raise ValueError("Missing inputs")
                group = [v for v in cases if v["arm"] == arm and v["method"] == k]
                if len(group) != 8 or any(
                    (v["max_l1_mm"] or 0) > 10.00001 for v in group
                ):
                    raise ValueError("Changed movement budget")
                rows.append(
                    {
                        "method": method,
                        "policy": arm + "_" + k,
                        "n": 8,
                        **{
                            t: counts[t]
                            for t in (
                                "syntax",
                                "dead",
                                "capped",
                                "changed",
                                "forced",
                                "tokens",
                            )
                        },
                        **{
                            t: z["status"].get(t, 0)
                            for t in (
                                "ok",
                                "no_match",
                                "generation_rejected",
                                "relation_rejected",
                            )
                        },
                        **{
                            t: z[t]
                            for t in (
                                "solver_failed",
                                "t2",
                                "strict",
                                "complete",
                                "matched",
                                "missing",
                                "unmatched",
                                "repair",
                                "harm",
                                "cd_n",
                            )
                        },
                        **{
                            j: sum(v[j] for v in group)
                            for j in ("n_gt", "n_pred", "moved", "t0_fail", "t1_fail")
                        },
                        "iou_ppm": round(z["iou"] * 1e6),
                        "f1_ppm": round(z["f1"] * 1e6),
                        "cd_um": round(z["cd_mm"] * 1000) if z["cd_n"] else 0,
                    }
                )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("trial", type=Path)
    args = ap.parse_args()
    table = compare(args.study, args.trial)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
