"""Verify the intervention records and rerun selected projections from source."""

import argparse
import csv
import json
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import gather_menu_transfer as exp
from sewable.gen.stitch_program import compact


def samples(rows):
    """Always test pilot and endpoints of the changed and differing subsets."""
    indices = set(range(1, 9))
    for key in ("changed", "different", "gather"):
        ids = [r["rank"] for r in rows if r[key]]
        if ids:
            indices.update([ids[0], ids[len(ids) // 2], ids[-1]])
    return sorted(indices)


def run(root, paired, refs, data, receipt):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store = exp.store.old
    store.private(root)
    folder = root / exp.STUDY
    meta = read(folder / "protocol.json")
    cfg, m = exp.base.old.p.check(root, paired, refs)
    if (
        meta["paired"] != cfg["paired"]
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(exp.__file__))
        or meta["spec"] != digest(exp.SPEC)
        or meta["helpers"] != signature(meta["helpers"])
        or meta["archives"] != exp.ARCHIVES
        or meta["modules"]
        != [
            digest(Path(v.__file__))
            for v in (
                exp.exchange,
                exp.pred,
                exp.base,
                exp.store,
                exp.pred.fit.law,
                exp.history.old.pred.height.exe.legacy,
            )
        ]
    ):
        raise ValueError("Code or data drift")
    grids = exp.pred.fit.law.catalog(root, data, cfg, m)
    parents = {k: store.bind(root / k, h) for k, h in exp.ARCHIVES.items()}
    files = store.bind(folder, receipt)
    store.base.check(folder, "all")
    rows = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: v[name] for k, v in parents.items()}
        row = store.checked(folder, files, i)
        row.pop("source")
        if row["input"] != sig:
            raise ValueError("Stale input")
        scores = row["scores"]
        old = store.checked(
            root / exp.history.old.STUDY, parents[exp.history.old.STUDY], i
        )
        if scores["aligned"] != {
            k: old["scores"]["joint_aligned"][k] for k in exp.FIELDS
        }:
            raise ValueError("Control drift")
        if row["changed"]:
            if not (
                row["reason"] == "change"
                and not scores["aligned"]["full_rule"]
                and all(scores[k]["full_rule"] for k in ("near", "center"))
            ):
                raise ValueError("Missing correction")
            if any(
                s["peak_um"] > 10000
                or s["joint"] != s["verified"] * s["self_pass"] * s["full_rule"]
                for s in scores.values()
            ):
                raise ValueError("Invalid score")
            for k in ("near", "center"):
                if (
                    int(row["projection"]["solutions"][k]["status"] == "ok")
                    != scores[k]["valid"]
                ):
                    raise ValueError("Uncounted failure")
        elif any(s != scores["aligned"] for s in scores.values()):
            raise ValueError("Changed an excluded row")
        rows.append(row)
    for name, expected in exp.tables(rows).items():
        p = folder / "all" / name
        with p.open(encoding="utf8") as f:
            values = [
                {k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in r.items()}
                for r in csv.DictReader(f)
            ]
        if values != expected or Path("reports", name).read_bytes().replace(
            b"\r\n", b"\n"
        ) != p.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("Published table drift")
    pop = store.cohort(paired, refs)
    for i in samples(rows):
        row = rows[i - 1]
        items = [store.checked(root / k, v, i) for k, v in parents.items()]
        expected = exp.evaluate(m, grids, pop[i - 1], items, row["input"])
        if {k: v for k, v in row.items() if k not in ("rank", "input")} != json.loads(
            compact(expected)
        ):
            raise ValueError(f"Rerun differs at {i}")
    print(
        "Verified 500 records and three tables, fresh evaluations",
        len(samples(rows)),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    run(**vars(p.parse_args()))
