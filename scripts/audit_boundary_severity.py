"""Quantify threshold crossings without relaxing the registered 3 mm decision rule."""

import argparse
from pathlib import Path

import numpy as np
from audit_boundary_lengths import METHODS, dependencies, failed
from predict_stitch_program import digest, read, record_json
from solve_boundary_guard import STAGES
from summarize_visual_mates import write


def severity(group, method, stage):
    values = []
    for row in group:
        v = row["errors"][method]
        stages = STAGES[1:] if stage == "joint" else [stage]
        extra = [
            max(0.0, max(y) - 3.0)
            for x, *y in zip(v["analytic"], *(v[k] for k in stages), strict=True)
            if x <= 3
        ]
        values.append([z for z in extra if z > 0])
    margins = [d for sub in values for d in sub]
    stats = {"designs": sum(bool(a) for a in values), "crossings": len(margins)}
    for key, delta in (
        ("above_10", 0.01),
        ("above_50", 0.05),
        ("above_100", 0.1),
        ("above_500", 0.5),
    ):
        stats[key] = sum(z > delta for z in margins)
        stats["designs_" + key] = sum(any(z > delta for z in sub) for sub in values)
    for k, q in (("median_um", 50), ("p95_um", 95), ("max_um", 100)):
        stats[k] = round(1000 * np.percentile(margins, q)) if margins else ""
    return stats


def run(boundary, actual, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    source = boundary / "all/done.json"
    proof = read(source)
    cfg = read(boundary / "protocol.json")
    sel = read(actual / "protocol.json")
    marker = actual / "verified/done.json"
    check = read(marker)
    if (
        cfg["source"] != sel["source"]
        or sel["sampling"] != cfg["code"]
        or proof["source"] != digest(boundary / "protocol.json")
        or check["source"] != digest(actual / "protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("audit_boundary_lengths.py"))
        or sel["code"] != digest(Path(__file__).with_name("verify_boundary_lengths.py"))
        or any(cfg[k] != v for k, v in dependencies().items())
    ):
        raise ValueError("Changed sampling")
    valid = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        item = read(boundary / name)
        if (
            item["source"] != proof["source"]
            or item["rank"] != i
            or proof["files"][name] != digest(boundary / name)
            or bool(item["verified"].get("median_count")) != (i in sel["selected"])
        ):
            raise ValueError("Changed subset")
        if not item["errors"]:
            continue
        if i in sel["selected"]:
            real = read(actual / name)
            if (
                digest(actual / name) != check["files"][name]
                or real["rank"] != i
                or real["source"] != check["source"]
            ):
                raise ValueError("Invalid file readback")
            for m in METHODS:
                for k in STAGES[1:]:
                    r = real["values"][m][k]
                    if (
                        r.get("issues")
                        or "failure" in r
                        or set(r["bad"]) != failed(item["errors"][m][k])
                    ):
                        raise ValueError("Different deployed results")
        valid.append(item)
    records = []
    for m in METHODS:
        for name, group in (
            ("all", valid),
            ("verified", [r for r in valid if r["verified"][m]]),
        ):
            if not group:
                continue
            for stage in (*STAGES[1:], "joint"):
                records.append(
                    dict(
                        method=m,
                        subset=name,
                        n=len(group),
                        stage=stage,
                        **severity(group, m, stage),
                    )
                )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(source),
            "actual": digest(marker),
        },
    )
    write(out / "summary.csv", records)
    print("complete", len(valid), len(records), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("boundary", "actual", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
