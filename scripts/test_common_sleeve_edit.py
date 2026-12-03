"""Construct one flat edit for both numerical editions of an otherwise identical source."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from export_repair_spec import NonrepresentableBezier, native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_paired_release_grading import comparable
from test_selective_sleeve_edit import score_cut, separate
from test_shared_sleeve_reach_families import save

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


def edited(c, dat):
    gid = c["gid"]
    f = dat.joinpath(*gid.split("__"))
    if digest(f / (f.name + "_design_params.yaml")) != c["design"]:
        raise ValueError("Changed controls")
    return native_spec(gid, f, min(1.2, c["truth"] + 0.05))


def run(a):
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    if len(cases) != 41 or read(a.bounds.parent / "protocol.json")[
        "registration"
    ] != digest(reg):
        raise ValueError("Wrong registry")
    if a.stage == "older":
        if scipy.__version__ != "1.14.1":
            raise ValueError("Wrong alternate edition")
        for n, c in enumerate(cases, 1):
            record_json(a.out / f"older{n}.json", edited(c, a.dataset))
        return
    if scipy.__version__ != "1.15.3":
        raise ValueError("Wrong current edition")
    with a.bounds.open(newline="") as f:
        base = list(csv.DictReader(f))
    if [int(r["rank"]) for r in base] != list(range(1, 42)):
        raise ValueError("Incomplete bound table")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "registration": digest(reg),
            "bounds": digest(a.bounds),
            "code": digest(Path(__file__)),
            "primary": "meet both future targets when both versions fit the independent published source",
            "scope": "flat cuts, author coefficient supplied, placement held to current version",
        },
    )
    rows = []
    with TemporaryDirectory(dir=a.out) as td:
        root = Path(td)
        env = dict(os.environ)
        env["PYTHONPATH"] = (
            str(a.older_lib.resolve()) + os.pathsep + env.get("PYTHONPATH", "")
        )
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "older",
                str(a.dataset),
                str(a.study),
                str(a.bounds),
                str(root),
            ],
            check=True,
            env=env,
        )
        for n, (c, b) in enumerate(zip(cases, base, strict=True), 1):
            p = root / f"current{n}.json"
            q = root / f"older{n}.json"
            doc = edited(c, a.dataset)
            record_json(p, doc)
            cur, old = load_garmentcode(doc), load_garmentcode(read(q))
            lo, hi = separate(cur, old)
            if (
                not np.isclose(lo, float(b["future_lower_mm"]), rtol=0, atol=1e-6)
                or ((hi is None) != (not b["future_upper_mm"]))
                or (hi is not None and abs(hi - float(b["future_upper_mm"])) > 1e-6)
            ):
                raise ValueError("Different future targets from frozen comparison")
            m = midpoint(doc, old)
            blend = root / f"middle{n}.json"
            if m is not None:
                record_json(blend, m)
            for method, path in (("current", p), ("older", q), ("midpoint", blend)):
                fits = (
                    [score_cut(path, t, True)[0] for t in (cur, old)]
                    if path.exists()
                    else [0, 0]
                )
                rows.append(
                    {
                        "rank": n,
                        "method": method,
                        "current_source": b["current_source"],
                        "older_source": b["older_source"],
                        "supported": int(path.exists()),
                        "current_future": fits[0],
                        "older_future": fits[1],
                        "both": fits[0] * fits[1],
                    }
                )
            for path in (p, q, blend):
                path.unlink(missing_ok=True)
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("compare", "older"))
    for k in ("dataset", "study", "bounds", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--older-lib", type=Path)
    a = p.parse_args()
    if a.stage == "compare" and not a.older_lib:
        p.error("Supply the alternate library")
    run(a)
