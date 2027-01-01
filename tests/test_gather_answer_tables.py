from experiments.structure import check_gather_reports as check


def test_gather_geometry_and_controls():
    check.check_controls_denominators_and_geometry_budget()


def test_gather_decision():
    check.check_split_and_decisions()


def test_gather_transition_totals():
    check.check_named_and_drawn_transitions_are_paired()


def test_answer_tables_in_manuscript_and_supplement():
    from pathlib import Path

    from tests.test_degree_forest_tables import records

    root = Path(__file__).resolve().parents[1]
    more = (root / "paper/additional_experiments.md").read_text(encoding="utf8")
    result = (root / "docs/gather-drawings-results.md").read_text(encoding="utf8")
    for row in records("one_gather_draw_scores"):
        if (
            row["group"] != "all"
            or row["stage"] != "final"
            or row["arm"] not in ("hh", "ha", "aa", "ah")
        ):
            continue
        label = row["reader"].title()
        for doc, empty, fields in (
            (more, "Original", ("complete", "verified", "joint", "t2", "t1_fail")),
            (
                result,
                "Neither",
                (
                    "complete",
                    "full_rule",
                    "self_pass",
                    "verified",
                    "joint",
                    "t2",
                    "t1_fail",
                ),
            ),
        ):
            cells = [label if row["arm"] != "hh" else empty, row["arm"].upper()]
            cells.extend(str(row[k]) for k in fields)
            cells.extend(
                f"{row[k] / 1e6:.5f}".removeprefix("0") for k in ("iou_ppm", "f1_ppm")
            )
            assert "| " + " | ".join(cells) + " |" in doc
