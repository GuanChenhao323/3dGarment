"""Transfer complete-edge tape calibration from seven releases to a third, disjoint block."""

import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from test_released_sleeve_tape import case, full_biases


@lru_cache(None)
def material_key(batch_body):
    cfg = yaml.safe_load(
        (batch_body / "dataset_properties_default_body.yaml").read_text()
    )["sim"]["config"]
    return hashlib.sha256(
        json.dumps(cfg["material"], sort_keys=True).encode()
    ).hexdigest()[:16]


def releases(reg, dataset):
    for rank, gid in enumerate(reg["cases"], 1):
        folder = dataset.joinpath(*gid.split("__"))
        sid = folder.name
        src = reg["native"][gid]
        design = folder / (sid + "_design_params.yaml")
        if (
            digest(design) != src["design_hash"]
            or digest(folder / (sid + "_specification.json")) != src["spec_hash"]
        ):
            raise ValueError("Registration and release no longer match")
        ratio = yaml.safe_load(design.read_text())["design"]["sleeve"][
            "connect_ruffle"
        ]["v"]
        if 1 <= ratio <= 1.2:
            yield rank, gid, folder, float(ratio), material_key(folder.parent)


def offsets(rows):
    return {
        k: [median(x[2] for x in rows if x[1] == k)] * 2 for k in ("underarm", "outer")
    }


def run(a):
    train, other, test = (read(p) for p in (a.train, a.previous, a.test))
    if [r["rank_range"] for r in (train, other, test)] != [
        [1153, 1280],
        [1281, 1408],
        [1025, 1152],
    ]:
        raise ValueError("Unexpected transfer blocks")
    seen = set(read(a.images))
    for reg in (train, other, test):
        ids = set(reg["cases"])
        if len(ids) != len(reg["cases"]) or seen.intersection(ids):
            raise ValueError("Overlapping transfer blocks")
        seen.update(ids)
    with a.donors.open() as f:
        sheet = {
            (int(r["rank"]), r["seam"]): r
            for r in csv.DictReader(f)
            if r["method"] == "flat"
        }
    donors = []
    for rank, _, _, ratio, material in releases(train, a.dataset):
        for seam in ("underarm", "outer"):
            row = sheet[rank, seam]
            if abs(float(row["ratio"]) - ratio) > 1e-9:
                raise ValueError("Mismatched donor coefficient")
            w = (ratio - 1) / 0.2
            flat = (1 - w) * float(row["low_mm"]) + w * float(row["high_mm"])
            donors.append((material, seam, float(row["unrounded_mm"]) - flat))
    if len(donors) != 14 or len(sheet) != 14:
        raise ValueError("Incomplete training sample")
    pooled = offsets(donors)
    native = full_biases(a.material_calibration)
    for rank, gid, folder, ratio, material in releases(test, a.dataset):
        matched = [x for x in donors if x[0] == material]
        libraries = {
            "simulated": native,
            "pooled": pooled,
            "matched_material": offsets(matched) if matched else pooled,
        }
        with TemporaryDirectory(dir=a.out.parent) as tmp:
            for row in case(
                a, gid, folder, rank, ratio, native, Path(tmp), libraries=libraries
            ):
                yield {
                    "material_group": material,
                    "matched_donors": len(matched) // 2,
                    **row,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "train",
        "previous",
        "test",
        "images",
        "dataset",
        "donors",
        "material_calibration",
        "out",
    ):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.decompose = False
    a.paired_reference = None
    a.audit_rounding = True
    rows = list(run(a))
    if not rows or len(rows) != 6 * len({r["rank"] for r in rows}):
        raise ValueError("Incomplete recipient results")
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
