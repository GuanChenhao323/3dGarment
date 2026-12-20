"""Localize whole-program gains and losses after a fixed-draft intervention."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_joint_commands import ALL
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest
from trace_command_transfer import LABELS

CHECKS = ("self_pass", "directed", "cut_directed", "stable_cut", "t2")
TRANSITIONS = {(0, 0): "neither", (1, 0): "gain", (0, 1): "loss", (1, 1): "both"}
PAIRS = (
    ("panel", "shape"),
    ("panel", "edge"),
    ("context", "panel"),
    ("context", "structure"),
    ("context", "original"),
    ("context", "mode"),
)


def transition(a, b):
    key = TRANSITIONS[a["full_rule"], b["full_rule"]]
    r = b if key == "loss" else a
    stage = (
        "absent"
        if key == "neither"
        else next((q for q in CHECKS if not r[q]), "passed")
    )
    if (stage == "passed") != bool(r["joint"]):
        raise ValueError("Joint endpoint disagreement")
    return key, stage


def table(rows, pairs=PAIRS):
    out = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Bad subset")
        for x, y in pairs:
            counts = {k: Counter() for k in TRANSITIONS.values()}
            for r in group:
                for s in ALL:
                    a, b = (r["scores"][s][m] for m in (x, y))
                    if any(a[k] != b[k] for k in ("matched", "complete")):
                        raise ValueError("Changed draft")
                    key, stage = transition(a, b)
                    c = counts[key]
                    c["events"] += 1
                    c[stage] += 1
                    for field in ("joint", "verified"):
                        diff = a[field] - b[field]
                        c[field + "_gain"] += int(diff > 0)
                        c[field + "_loss"] += int(diff < 0)
            for key, c in counts.items():
                out.append(
                    {
                        "subset": sub,
                        "arm": x,
                        "baseline": y,
                        "programs": key,
                        **{
                            q: c[q]
                            for q in (
                                "events",
                                "absent",
                                *CHECKS,
                                "passed",
                                "joint_gain",
                                "joint_loss",
                                "verified_gain",
                                "verified_loss",
                            )
                        },
                    }
                )
    return out


def run(root, published):
    private(root)
    reports = []
    for folder, script in (
        ("free_panel_report", "report_free_panel_roles"),
        ("role_num_report", "report_anonymous_execution"),
    ):
        f = root / folder
        _, files = inputs(f, "all", script)
        reports.append([checked(f, files, i) for i in range(1, 501)])
        print(folder, digest(f / "all/done.json"))
    rows = []
    for a, b in zip(*reports, strict=True):
        if (
            any(a[k] != b[k] for k in ("rank", *LABELS))
            or a["input"][-1] != b["input"][-1]
        ):
            raise ValueError("Different initial projection")
        scores = {}
        for s in ALL:
            p, q = a["scores"][s], b["scores"][s]
            if any(p[m] != q[m] for m in p.keys() & q.keys()):
                raise ValueError("Changed controls")
            scores[s] = {**p, **q}
        rows.append({**a, "scores": scores})
    data = render(table(rows))
    name = "panelpath_counts.csv"
    dest = root / "panel_paths" / "all" / name
    if not published and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    if (
        dest.read_bytes() != data
        or published
        and (Path("reports") / name).read_bytes() != data
    ):
        raise ValueError("Changed counts")
    print(name, digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
