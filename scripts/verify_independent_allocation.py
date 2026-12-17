"""Verify the original sealed allocation study in its own public report directory."""

import argparse
from pathlib import Path

from summarize_supported import (
    SOURCES,
    checked,
    digest,
    inputs,
    join,
    private,
    render,
    tables,
)

REPORT = "24943b1ed3d34e7aec6dc4ef5aad8490a9a766e95d892e20331344f83ef8bc4a"


def run(root):
    private(root)
    out = root / "supported_report"
    if digest(out / "all/done.json") != REPORT:
        raise ValueError("Wrong receipt")
    m, _ = inputs(out, "all", "summarize_supported")
    if m["plan"] != digest(Path("docs/supported-rematch.md")) or m["sources"] != {
        k: digest(root / k / "all/done.json") for k in SOURCES
    }:
        raise ValueError("Changed comparison")
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    rows = []
    for i in range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(join(*items, sig))
    for name, records in tables(rows).items():
        raw = render(records)
        if (
            raw != (out / "all" / name).read_bytes()
            or raw != (Path("reports/independent_allocation") / name).read_bytes()
        ):
            raise ValueError("Changed table " + name)
    print("Verified all independent allocations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
