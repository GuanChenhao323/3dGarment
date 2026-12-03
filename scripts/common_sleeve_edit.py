"""Export a single flat sleeve edit that meets both supplied candidate patterns within the registered 3 mm tolerance."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from export_repair_spec import NonrepresentableBezier, native_edges
from test_paired_release_grading import comparable
from test_selective_sleeve_edit import score_cut, separate

from sewable.core.pattern import load_garmentcode


def midpoint(doc, other):
    current = load_garmentcode(doc)
    if not comparable(current, other):
        return None
    for name, p in current.panels.items():
        q = other.panels[name]
        p.vertices[:] = (p.vertices + q.vertices) / 2
        for e, f in zip(p.edges, q.edges, strict=True):
            if e.kind == "arc":
                if (e.center_side, e.large_arc) != (f.center_side, f.large_arc):
                    return None
                e.radius = (e.radius + f.radius) / 2
            else:
                for j in range(1, len(e.pts) - 1):
                    e.pts[j] = (e.pts[j] + f.pts[j]) / 2
        p.sync_edges()
    try:
        return native_edges(doc, current)[0]
    except NonrepresentableBezier:
        return None


def resolve(first, second, output):
    docs = [read(p) for p in (first, second)]
    refs = [load_garmentcode(d) for d in docs]
    lo, hi = separate(*refs)
    evidence = {"separation_lower_mm": lo, "separation_upper_mm": hi, "checks": {}}
    if lo > 6:
        return dict(evidence, status="separated")
    with TemporaryDirectory(dir=output.parent) as td:
        temp = Path(td) / "cut.json"
        for label in ("first", "second", "midpoint"):
            if label == "midpoint":
                trial = midpoint(docs[0], refs[1])
                if trial is None:
                    evidence["checks"][label] = None
                    continue
                temp.write_text(json.dumps(trial, allow_nan=False))
            else:
                shutil.copyfile(first if label == "first" else second, temp)
            checks = [score_cut(temp, target, True)[0] for target in refs]
            evidence["checks"][label] = checks
            if all(checks):
                os.link(temp, output)
                return dict(evidence, status="common_cut", selected=label)
    return dict(evidence, status="unresolved")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("first", "second", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output path")
    print(json.dumps(resolve(a.first, a.second, a.output), allow_nan=False))
