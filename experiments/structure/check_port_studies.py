"""Verify all S67–S73 case receipts, pilot identity, protocols and published totals."""

import argparse
from pathlib import Path

import torch
from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read

from experiments.structure import (
    grade_assemble_late,
    grade_port_contraction,
    grade_port_peak,
    grade_port_profiles,
    port_recombine,
    port_switch,
)


def verify(mod, receipt, features, root, paired, refs):
    out = root / mod.STUDY
    if digest(out / "all/done.json") != receipt:
        raise ValueError(f"Changed receipt {out.name}")
    for part in ("first", "all"):
        mod.base.check(out, part)
    files = read(out / "all/done.json")["files"]
    pilot = read(out / "first/done.json")["files"]
    if not all(files[k] == v for k, v in pilot.items()) or any(
        f"case_{i:03d}.json" not in pilot for i in PILOT
    ):
        raise ValueError("Pilot mismatch")
    spec = (
        mod.protocol(features, paired, refs)
        if hasattr(mod, "tables")
        else mod.protocol(features, paired)
    )
    if read(out / "protocol.json") != spec:
        raise ValueError("Protocol mismatch")
    sig = digest(out / "protocol.json")
    records = [checked(out, files, i) for i in range(1, 501)]
    if not all(z["source"] == sig and z["rank"] == i for i, z in enumerate(records, 1)):
        raise ValueError("Crossed inputs")
    if hasattr(mod, "tables"):
        for name, rows in mod.tables(records).items():
            if (
                not render(rows)
                == (out / "all" / name).read_bytes()
                == Path("reports", name).read_bytes()
            ):
                raise ValueError(f"Changed summary {name}")
    print(out.name, receipt[:12], flush=True)


def run(features, root, paired, refs):
    private(root)
    torch.set_num_threads(1)
    for mod, receipt in [
        (
            port_switch,
            "0db73c14309fbe2c917f97b515eb97cdfed8789d8d9bc1210d7ef54f84311364",
        ),
        (grade_port_contraction.selector, grade_port_contraction.PRED),
        (
            grade_port_contraction,
            "e70e02312af0f7846c808771247bc294a102c7ffd4d66e24669853e711861a11",
        ),
        (grade_port_peak.selector, grade_port_peak.PRED),
        (
            grade_port_peak,
            "14e53d5c7f5c3601b5188b101282dd89951184b98a7d20babdd83c1c03750399",
        ),
        (
            port_recombine,
            "c175a3cfa58b16783212045373547f2fda4343f9df66d3138f8d0ada2934934e",
        ),
        (grade_port_profiles.gen, grade_port_profiles.PRED),
        (
            grade_port_profiles,
            "e4efc19eb6165fef9fbad00d2304dc7e829de7e3f8bcccb6577f78581fb3427f",
        ),
        (grade_assemble_late.prev, grade_assemble_late.PRIOR),
        (grade_assemble_late.src, grade_assemble_late.PRED),
        (
            grade_assemble_late,
            "48dff9aa6477a35542416a72708b158d742f6596abd13a7dfafe5fdcf914d706",
        ),
    ]:
        verify(mod, receipt, features, root, paired, refs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
