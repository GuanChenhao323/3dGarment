"""Select among pinned native drafting environments at the sender using only intact source paper."""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import scipy
from edit_matched_cap_intents import read
from exchange_blind_sleeves import shared, template
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves

VERSIONS = ("1.15.3", "1.14.1", "1.13.1")


def draft_file(a):
    bounds, draft = template(read(a.shared), a.body)
    q = unpack_sleeves(bytes.fromhex(a.header), bounds)
    a.out.write_text(
        json.dumps(
            {
                "version": scipy.__version__,
                "numpy": np.__version__,
                "svg": importlib.metadata.version("svgpathtools"),
                "paper": draft(q),
            },
            allow_nan=False,
        )
    )


def assess(a, item, rank, root):
    act = prepare_actions(a.data, item)
    sample = a.data.joinpath(*item["gid"].split("__"))
    config = sample / (sample.name + "_design_params.yaml")
    body = sample / (sample.name + "_body_measurements.yaml")
    header = pack_sleeves("11", act.declared, act.bounds, bilateral_bits=7)
    q = unpack_sleeves(header, act.bounds)
    template_file = root / "shared.json"
    shared(SimpleNamespace(gid=item["gid"], design=config, out=template_file))
    current = act.draft(q)
    candidates = [current]
    for overlay, version in zip((a.middle, a.older), VERSIONS[1:], strict=True):
        out = root / (version + ".json")
        env = dict(
            os.environ, PYTHONPATH=str(overlay) + os.pathsep + os.environ["PYTHONPATH"]
        )
        subprocess.run(
            [
                sys.executable,
                __file__,
                "draft",
                str(template_file),
                str(body),
                header.hex(),
                str(out),
            ],
            env=env,
            check=True,
        )
        record = read(out)
        if (record["version"], record["numpy"], record["svg"]) != (
            version,
            np.__version__,
            importlib.metadata.version("svgpathtools"),
        ):
            raise ValueError("Unexpected native environment")
        candidates.append(record["paper"])
    intended = {"release": act.source, "redraft": act.draft(act.declared)}
    targets = {"release": act.target, "redraft": act.draft(act.future(act.declared))}
    future = act.draft(act.future(q))
    rows = []
    for origin, source in intended.items():
        grades = [metric(c, source) for c in candidates]
        # Minimize lost joins, then maximum discrepancy across the three mm criteria.
        best = min(
            (i for i in range(3) if grades[i]["lost"] is not None),
            default=None,
            key=lambda i: (
                grades[i]["lost"],
                max(grades[i][k] for k in ("sleeve_mm", "other_mm", "cap_mm")),
                i,
            ),
        )
        for receipt, incoming in intended.items():
            for name, idx in [*zip(VERSIONS, range(3), strict=True), ("sender", best)]:
                if idx is None:
                    rows.append(
                        {
                            "rank": rank,
                            "source": origin,
                            "receipt": receipt,
                            "method": name,
                            "selected": "unavailable",
                            "bytes": 0,
                            "repair": 0,
                            "edit": 0,
                            "joint": 0,
                            "repair_mm": None,
                            "other_mm": None,
                            "edit_mm": None,
                            "other_edit_mm": None,
                        }
                    )
                    continue
                wire = bytes((header[0] | (idx << 6), header[1]))
                j = wire[0] >> 6
                if unpack_sleeves(bytes((wire[0] & 63, wire[1])), act.bounds) != q:
                    raise ValueError("Version code changed decoded amounts")
                cut = deepcopy(incoming)
                cut["pattern"]["panels"] = candidates[j]["pattern"]["panels"]
                edited = relative(cut, current, future)
                rp, ep = metric(cut, source), metric(edited, targets[origin])
                rows.append(
                    {
                        "rank": rank,
                        "source": origin,
                        "receipt": receipt,
                        "method": name,
                        "selected": VERSIONS[j],
                        "bytes": len(wire),
                        "repair": rp["full"],
                        "edit": ep["full"],
                        "joint": int(rp["full"] and ep["full"]),
                        "repair_mm": rp["sleeve_mm"],
                        "other_mm": rp["other_mm"],
                        "edit_mm": ep["sleeve_mm"],
                        "other_edit_mm": ep["other_mm"],
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if scipy.__version__ != VERSIONS[0] or read(a.previous / "protocol.json")[
        "cohort"
    ] != digest(plan):
        raise ValueError("Wrong base environment or roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "previous": digest(a.previous / "scores.csv"),
            "code": digest(Path(__file__)),
            "versions": VERSIONS,
            "selection": "sender uses source repair only: fewest lost joins then smallest maximum of sleeve, other panel and cap discrepancies; fixed current-environment edit",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] == "11":
            dest = a.out / f"r{rank:03}.csv"
            if not dest.exists():
                with TemporaryDirectory(dir=a.out) as tmp:
                    atomic_table(dest, assess(a, item, rank, Path(tmp)))
            rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    draft = sub.add_parser("draft")
    for key in ("shared", "body"):
        draft.add_argument(key, type=Path)
    draft.add_argument("header")
    draft.add_argument("out", type=Path)
    draft.set_defaults(fn=draft_file)
    trial = sub.add_parser("trial")
    for k in ("data", "cohort", "previous", "middle", "older", "out"):
        trial.add_argument(k, type=Path)
    trial.set_defaults(fn=run)
    a = p.parse_args()
    a.fn(a)
