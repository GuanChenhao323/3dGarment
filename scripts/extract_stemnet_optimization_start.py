"""Regrade the exact saved GPU prediction immediately preceding each optimized observation."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table


def run(a):
    opt = read(a.optimized / "protocol.json")
    cpu = read(a.forward / "protocol.json")
    for key in (
        "enrollment",
        "split",
        "weights_md5",
        "encoder",
        "model_source",
        "body",
    ):
        if opt[key] != cpu[key]:
            raise ValueError(f"Changed comparator metadata: {key}")
    if (opt["device"], opt["steps"], cpu["device"], cpu["steps"]) != (
        "cuda",
        1000,
        "cpu",
        0,
    ):
        raise ValueError(
            "Expected saved GPU optimization and original CPU forward pass"
        )
    official = table(a.optimized / "measurements.csv")
    if [int(r["rank"]) for r in official] != list(range(1, len(official) + 1)):
        raise ValueError("Incomplete optimization results")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            **{k: v for k, v in opt.items() if k != "steps"},
            steps=0,
            optimized=digest(a.optimized / "measurements.csv"),
            cpu=digest(a.forward / "measurements.csv"),
            extract_script=digest(Path(__file__)),
            stage="saved optimization start",
        ),
    )
    rows = []
    for src in official:
        n = int(src["rank"])
        f = f"r{n:03}.json"
        result, other = read(a.optimized / f), read(a.forward / f)
        if any(result[k] != other[k] for k in ("surface", "seed")):
            raise ValueError("Input or sampling seed changed")
        old, base, final = result["initial"], other["stemnet"], result["stemnet"]
        if (
            list(map(float, (src["left_factor"], src["right_factor"])))
            != final["factors"]
        ):
            raise ValueError("Unexpected optimized row")
        record_json(a.out / f, {**result, "stemnet": old})
        rows.append(
            dict(
                rank=n,
                split=src["split"],
                left_present=int(old["sleeves"][0]),
                right_present=int(old["sleeves"][1]),
                left_factor=old["factors"][0],
                right_factor=old["factors"][1],
                max_cpu_gpu_difference=max(
                    abs(x - y) for x, y in zip(old["factors"], base["factors"])
                ),
                cpu_gpu_threshold_changes=sum(
                    (x > 1.1) != (y > 1.1)
                    for x, y in zip(old["factors"], base["factors"])
                ),
            )
        )
    atomic_table(a.out / "measurements.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("optimized", "forward", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
