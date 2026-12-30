"""Verify sealed assignment rows, inputs and aggregate tables without recomputing geometry."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import (
    draw_count_conditioned,
    grade_count_conditioned,
    height_target_order,
    reference_order_t2,
)

STUDIES = {
    "order": height_target_order,
    "draw": draw_count_conditioned,
    "grade": grade_count_conditioned,
    "reference": reference_order_t2,
}


def check(root, module, receipt):
    store = module.store
    store.old.private(root)
    path = root / module.STUDY
    cfg = read(path / "protocol.json")
    source = digest(path / "protocol.json")
    if cfg["code"] != digest(Path(module.__file__)):
        raise ValueError("Changed study code")
    spec = module.draw.SPEC if module is grade_count_conditioned else module.SPEC
    if cfg["spec"] != digest(spec):
        raise ValueError("Changed protocol")
    index = store.old.bind(path, receipt)
    parents = {k: store.old.bind(root / k, h) for k, h in cfg["archives"].items()}
    rows = []
    for i in range(1, 501):
        row = store.old.checked(path, index, i)
        if (
            row.pop("source") != source
            or row["rank"] != i
            or row["input"]
            != {k: arc[f"case_{i:03d}.json"] for k, arc in parents.items()}
        ):
            raise ValueError("Different upstream record")
        if module is draw_count_conditioned:
            if row["same"] != int("a" not in row) or (
                not row["changed"] and not row["same"]
            ):
                raise ValueError("Inconsistent drawing reuse")
            if (
                "a" in row
                and "rules" in row["a"]
                and row["a"]["rules"] != row["h"]["rules"]
            ):
                raise ValueError("Unequal commands")
        rows.append(row)
    tables = None if module is draw_count_conditioned else module.tables(rows)
    store.prior.model.save(path, "first", rows[:8], True)
    store.prior.model.save(path, "all", rows, True, tables)
    print(
        module.STUDY,
        "verified",
        len(rows),
        "row hashes and",
        len(tables or {}),
        "tables",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("receipt")
    args = parser.parse_args()
    check(args.root, STUDIES[args.study], args.receipt)
