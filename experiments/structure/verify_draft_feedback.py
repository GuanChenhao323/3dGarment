"""Rebuild the S447 report from both sealed archives, without repeating the optimizer."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_draft_feedback as study
from experiments.structure import trace_draft_feedback as trace

DRAW = "6704007b89c34a6d55784bb4a4c7cd67e131fb3fbec6490ce542829c7c3f20a7"
GRADE = "05c0c5c16a603e3f3b6f829d30b79fa6d2e8125831f7949842d669d454770fea"


def verify(root, full):
    store = study.store
    store.old.private(root)
    path = root / study.STUDY
    cfg = read(path / "protocol.json")
    if (
        cfg["code"] != digest(Path(study.__file__))
        or cfg["archives"][study.draw.STUDY] != DRAW
        or cfg["spec"] != digest(study.draw.SPEC)
    ):
        raise ValueError("Grade protocol changed")
    draws = store.old.bind(root / study.draw.STUDY, DRAW)
    sealed = store.old.bind(path, GRADE)
    rows = []
    for i in range(1, 501 if full else 9):
        row = store.old.checked(path, sealed, i)
        if (
            row["input"][study.draw.STUDY] != draws[f"case_{i:03d}.json"]
            or row["rank"] != i
        ):
            raise ValueError("Changed drawing")
        rows.append(row)
    store.prior.model.save(
        path,
        "all" if full else "first",
        rows,
        True,
        study.tables(rows) if full else None,
    )
    if full and trace.render(trace.tables(rows)) != trace.REPORT.read_bytes():
        raise ValueError("Trace changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--full", action="store_true")
    verify(**vars(parser.parse_args()))
