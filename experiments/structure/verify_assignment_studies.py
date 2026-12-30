"""Verify sealed assignment rows, inputs and aggregate tables without recomputing geometry."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import (
    amount_timing_oracle,
    draw_boundary_geometry,
    draw_count_conditioned,
    draw_joint_conditions,
    grade_boundary_geometry,
    grade_count_conditioned,
    grade_joint_conditions,
    height_target_order,
    reference_order_t2,
)

STUDIES = {
    "boundary": draw_boundary_geometry,
    "projected": grade_boundary_geometry,
    "amount": amount_timing_oracle,
    "order": height_target_order,
    "draw": draw_count_conditioned,
    "grade": grade_count_conditioned,
    "reference": reference_order_t2,
    "joint_draw": draw_joint_conditions,
    "joint_grade": grade_joint_conditions,
}


def check(root, module, receipt):
    store = module.store
    store.old.private(root)
    path = root / module.STUDY
    cfg = read(path / "protocol.json")
    source = digest(path / "protocol.json")
    if cfg["code"] != digest(Path(module.__file__)):
        raise ValueError("Changed study code")
    if module in (grade_count_conditioned, grade_joint_conditions):
        spec = module.draw.SPEC
    elif module is grade_boundary_geometry:
        spec = module.pred.SPEC
    else:
        spec = module.SPEC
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
        if module is draw_joint_conditions:
            items = [
                store.old.checked(root / k, parents[k], i) for k in module.ARCHIVES
            ]
            plan, _, rules = module.inputs(items, row["input"])
            if row["changed"] != int(rules["a"] != rules["m"]):
                raise ValueError("Wrong conditioning contrast")
            if row["same"] != int("m" not in row["entries"]) or (
                not row["changed"] and not row["same"]
            ):
                raise ValueError("Incorrect drawing reuse")
            for arm, rec in row["entries"].items():
                if rec["drawing"]["status"] != "ok":
                    if (
                        rec["rejection"] != rec["drawing"]["status"]
                        or "solutions" in rec
                    ):
                        raise ValueError("Unreported rejection")
                    continue
                expected = rules if arm == "a" else {k: rules[k] for k in ("a", "m")}
                if (
                    rec["rules"] != expected
                    or set(rec["solutions"]) != set(expected)
                    or rec["drawing"]["geometry"]["stitches"] != plan["stitches"]
                ):
                    raise ValueError("Changed Joint output")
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
        if module is draw_boundary_geometry:
            items = [store.old.checked(root / k, v, i) for k, v in parents.items()]
            plan, same, entry, rules = module.prepare(items, row["input"])
            if row["same"] != int(same) or (
                same and row["drawing"] != entry["drawing"]
            ):
                raise ValueError("Inconsistent shared boundary drawing")
            if row["drawing"]["status"] == "ok" and (
                row["rules"] != rules
                or row["drawing"]["geometry"]["stitches"] != plan["stitches"]
                or set(row["solutions"]) != set(rules)
            ):
                raise ValueError("Changed boundary commands or partners")
        rows.append(row)
    draws = (draw_count_conditioned, draw_boundary_geometry, draw_joint_conditions)
    tables = None if module in draws else module.tables(rows)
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
