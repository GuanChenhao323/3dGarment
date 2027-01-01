"""Distinguish discrete peer gaps from numerical range and coupling limits."""

import argparse
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json

from experiments.structure import program_peer_audit as audit

SPEC = Path("docs/program-interpolation.md")
STUDY = "program_interpolation"
RECEIPTS = (
    "8a6ba52a5d3f7d023d3ab4aec68386b273883efbc6d07fa8d31bc83bac96d026",
    "55c7aae9c34ab3b302d3913f23743983833320c52089d68d2601bf96b6d8f79d",
)


def mix(x, y, L, b):
    """Return a peer pair and shared coefficient, or certify no segment."""
    ok = (np.abs(x - y) * L <= 3 * b).all(1)
    if ok.any():
        j = int(ok.argmax())
        return j, j, 0.0
    radius = 3 * b / L
    if (x.min(0) > y + radius).any() or (x.max(0) < y - radius).any():
        return None
    for i, a in enumerate(x[:-1]):
        d = x[i + 1 :] - a
        fixed = d == 0
        safe = np.where(fixed, 1.0, d)
        lo = (y - radius - a) / safe
        hi = (y + radius - a) / safe
        left = np.where(fixed, 0.0, np.minimum(lo, hi)).max(1).clip(min=0.0)
        right = np.where(fixed, 1.0, np.maximum(lo, hi)).min(1).clip(max=1.0)
        possible = (left <= right) & ~(fixed & (np.abs(a - y) * L > 3 * b)).any(1)
        if possible.any():
            k = int(possible.argmax())
            return i, i + k + 1, float((left[k] + right[k]) / 2)
    return None


def check_one(arr, ids, i):
    y, L, b = arr[i, :, :3].T
    other = [j for j in range(len(ids)) if j != i]
    x = arr[other, :, 0]
    parts = defaultdict(list)
    for j, p in enumerate(arr[i, :, 3:]):
        parts[tuple(p)].append(j)
    split = {
        "whole": [list(range(len(y)))],
        "bundle": list(parts.values()),
        "scalar": [[j] for j in range(len(y))],
    }
    info = {}
    for key, groups in split.items():
        choices = []
        avail = True
        for g in groups:
            result = mix(x[:, g], y[g], L[g], b[g])
            if result is None:
                avail = False
                choices.append(None)
                continue
            a, c, t = result
            z = x[a, g] + t * (x[c, g] - x[a, g])
            if not (0 <= t <= 1 and np.all(np.abs(z - y[g]) * L[g] <= 3 * b[g] + 1e-9)):
                raise ValueError("Nonconstructive interpolation")
            choices.append([ids[other[a]], ids[other[c]], t])
            avail &= a == c
        info[key] = int(avail)
        info[key + "_mix"] = int(None not in choices)
        info[key + "_choices"] = choices
    missing = np.array([v is None for v in info["scalar_choices"]], dtype=bool)
    nearest = np.clip(y, x.min(0), x.max(0))
    if not np.array_equal(missing, np.abs(nearest - y) * L > 3 * b):
        raise ValueError("Scalar range mismatch")
    for k, mask in (("gather", b == y), ("ease", b != y)):
        info[k] = int(mask.sum())
        info[k + "_outside"] = int((mask & missing).sum())
    return info


def analyze(groups, data, prior, parents):
    reports = []
    for ids, r, p in zip(groups.values(), prior, parents, strict=True):
        if r["ids"] != ids:
            raise ValueError("Changed program")
        if len(ids) < 2:
            continue
        arr = np.stack([data[i] for i in ids])
        for i, rank in enumerate(ids):
            row = check_one(arr, ids, i)
            if row["whole"] != int(p["counts"][i] > 0) or any(
                row[k] != p[k][i] for k in ("bundle", "scalar")
            ):
                raise ValueError("Peer support drift")
            reports.append(
                {"rank": rank, "conflict": r["conflict"], "size": len(ids), **row}
            )
    tables = []
    for name in ("repeated", "conflict", "three"):
        rows = [
            r
            for r in reports
            if name == "repeated"
            or (r["conflict"] and (name == "conflict" or r["size"] >= 3))
        ]
        if rows:
            tables.append(
                {
                    "group": name,
                    "n": len(rows),
                    **{
                        k: sum(r[k] for r in rows)
                        for k in (
                            "whole",
                            "whole_mix",
                            "bundle",
                            "bundle_mix",
                            "scalar",
                            "scalar_mix",
                            "gather",
                            "gather_outside",
                            "ease",
                            "ease_outside",
                        )
                    },
                }
            )
    return reports, tables


def run(root, paired, full, published):
    if digest(
        paired / "paired.json"
    ) != audit.source.PAIRED or not root.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Different program source")
    which = "all" if full else "first"
    path = root / STUDY
    out = path / which
    if (full and not (path / "first/done.json").exists()) or (
        published and not (out / "done.json").exists()
    ):
        raise ValueError("Missing prior")
    out.mkdir(exist_ok=True, parents=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "training": audit.config(paired),
        "peer": digest(Path(audit.__file__)),
    }
    record_json(path / "protocol.json", tag)

    def cases(name, receipt):
        directory = root / name / which
        done = read(directory / "done.json")
        if (
            digest(directory / "done.json") != receipt
            or digest(directory / "cases.json") != done["cases"]
        ):
            raise ValueError("Changed cohort")
        return read(directory / "cases.json")["named"]

    prior = cases("program_conflicts", audit.RECEIPTS[int(full)])
    parents = cases(audit.STUDY, RECEIPTS[int(full)])
    groups = defaultdict(list)
    data = {}
    for i, r in enumerate(
        islice(audit.records(paired / "program.train.jsonl"), 10000 if full else 128), 1
    ):
        if r["split"] != "train":
            raise ValueError("Different split")
        k, names, data[i] = audit.sample(audit.json.loads(audit.target_of(r)))
        groups[k, names].append(i)
    reports, tables = analyze(groups, data, prior, parents)
    audit.source.save_tables(
        out, {"program_interpolation_scores.csv": tables}, full and published
    )
    record_json(out / "cases.json", reports)
    record_json(
        out / "done.json",
        {
            "study": digest(path / "protocol.json"),
            "cases": digest(out / "cases.json"),
            "table": digest(out / "program_interpolation_scores.csv"),
        },
    )
    print(STUDY, which, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
