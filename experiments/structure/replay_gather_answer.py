"""Repeat the sealed geometric grading and check private tables before exporting results."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read

from experiments.structure import grade_gather_answer as study
from experiments.structure import trace_gather_answer as trace

DRAW = "3e648368dcafd0cf728265c64ae286484e92559e581894953cc765ac5d9c2c60"


def audit(root, paired, refs, receipt, full, published):
    store = study.store
    store.old.private(root)
    path = root / study.STUDY
    cfg = read(path / "protocol.json")
    sources = {
        study.draw.STUDY: DRAW,
        study.past.STUDY: study.old.HISTORY,
        study.old.STUDY: study.COUNT,
        **study.draw.ARCHIVES,
    }
    if not (
        cfg["archives"] == sources
        and cfg["code"] == digest(Path(study.__file__))
        and cfg["spec"] == digest(study.draw.SPEC)
        and cfg["refs"] == digest(refs)
        and cfg["paired"] == digest(paired / "paired.json")
        and read(root / study.draw.STUDY / "protocol.json")["code"]
        == digest(Path(study.draw.__file__))
    ):
        raise ValueError("Changed input sources")
    score_index = store.old.bind(path, receipt) if full else sealed(path, "first")
    indices = {k: store.old.bind(root / k, v) for k, v in sources.items()}
    pop = store.old.cohort(paired, refs)
    rows = []
    joined = []
    for i in range(1, 501 if full else 9):
        name = f"case_{i:03d}.json"
        inputs = {k: store.old.checked(root / k, v, i) for k, v in indices.items()}
        sig = {k: v[name] for k, v in indices.items()}
        original = store.old.checked(path, score_index, i)
        rebuilt = {
            "rank": i,
            "input": sig,
            **study.evaluate(list(inputs.values()), sig, pop[i - 1]),
        }
        if (
            json.loads(
                store.compact({**rebuilt, "source": digest(path / "protocol.json")})
            )
            != original
        ):
            raise ValueError(f"Changed grade at {i}")
        rows.append(rebuilt)
        joined.append((rebuilt, inputs[study.draw.responses.STUDY]))
        if i == 8:
            store.prior.model.save(path, "first", rows, True)
        if i % 25 == 0:
            print(i, flush=True)
    if full:
        tables = study.tables(rows)
        store.prior.model.save(path, "all", rows, True, tables if published else None)
        for name, table in tables.items():
            if render(table) != (path / "all" / name).read_bytes():
                raise ValueError("Changed private aggregate")
        if published and render(trace.summarize(joined)) != trace.REPORT.read_bytes():
            raise ValueError("Changed published trace")
        print("Verified private tables", len(tables), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    audit(**vars(p.parse_args()))
