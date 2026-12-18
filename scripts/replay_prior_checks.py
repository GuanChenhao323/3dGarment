"""Recheck T2 failure categories on the six transitions without publishing identities."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from cross_prior_execution import EXEC, RES
from draw_port_stream import checked
from grade_program_peers import study
from paired_controls import references
from predict_stitch_program import digest
from score_stitch_program import parse_output, reference

from sewable.check import check_pattern
from sewable.eval.sewability import intent_transfer, t2_from_report


def run(val, refs, draw, lookup, root):
    cases, texts, _, _ = study(val, refs, draw, lookup)
    base = root / "prior_exec"
    res = base / "residuals"
    if digest(res / "all/done.json") != RES or digest(base / "all/done.json") != EXEC:
        raise ValueError("Wrong cohort")
    _, idx = inputs(res, "all", "trace_prior_residuals")
    _, sol = inputs(base, "all", "execute_amount_prior")
    selected = {}
    for i in range(1, 501):
        row = checked(res, idx, i)
        if "changed_outcome" in row["tags"]:
            selected[i] = row
    if len(selected) != 6:
        raise ValueError("Changed subset")
    targets = references(cases, "val", refs)
    counts = Counter()
    for i, row in selected.items():
        p = parse_output(texts[i - 1], "program")[0]
        gt, graph = reference(targets[cases[i - 1]["garment_id"]])
        mapping, _ = intent_transfer(p, gt, graph)
        prior = checked(base, sol, i)["solutions"]["prior"]
        for k, v in p.panels.items():
            v.vertices[:] = prior["vertices"][k]
            v.sync_edges()
        rep = check_pattern(p, mapping).to_json()
        if int(t2_from_report(rep)) != row["t2"]:
            raise ValueError("Changed T2")
        reasons = {
            r["check"]
            for r in rep["items"]
            if r["level"] in ("T0", "T2") and r["status"] == "fail"
        }
        counts[
            "new" if "new" in row["tags"] else "lost",
            int(bool(row["prior"]["failed"])),
            tuple(sorted(reasons)),
        ] += 1
    for k, v in sorted(counts.items()):
        print(k, v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
