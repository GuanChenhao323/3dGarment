"""Localize whole-program gains and losses after a fixed-draft intervention."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from check_request_gate import radius
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_anonymous_amounts import BLIND
from execute_anonymous_amounts import SLOTS as VALUES
from execute_free_panel_roles import SLOTS as READERS
from grade_joint_commands import ALL
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest
from score_stitch_program import parse_output
from trace_command_transfer import LABELS

from sewable.gen.stitch_program import compact, expand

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


def measure(d, p, v, scores):
    """Resolve only missed self-checks on complete emitted requests, without a reference."""
    memo = {}
    for s, arms in scores.items():
        for k, z in arms.items():
            if (
                not z["full_rule"]
                or z["self_pass"]
                or k not in {t for pair in PAIRS for t in pair}
            ):
                continue
            if k in READERS.values():
                index = next(slot for slot, name in READERS.items() if name == k)
                e = (d["entries"] + p["fresh"])[p["runs"][s][index]]
            elif k in ("structure", "context"):
                index = next(slot for slot, name in VALUES.items() if name == k)
                e = (d["entries"] + v["fresh"])[v["runs"][s][index]]
            else:
                e = d["entries"][d["runs"][s][k]]
            u = e["draft"]
            if not z["valid"] or u != d["entries"][d["runs"][s]["original"]]["draft"]:
                raise ValueError("Missing common geometry")
            key = u, compact(e["rules"])
            if key not in memo:
                obj = d["drawings"][u]["geometry"]
                pattern = parse_output(compact(obj), "geometry")[0]
                memo[key] = radius(pattern, expand(obj, e["rules"]))
            z["radius"] = memo[key]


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
                    if stage == "self_pass":
                        mm = (b if key == "loss" else a)["radius"]
                        if mm is None:
                            c["infeasible"] += 1
                        else:
                            c["above" if mm > 10.00001 else "within"] += 1
                            c["min_um"] = min(
                                c.get("min_um", float("inf")), round(1000 * mm)
                            )
                            c["max_um"] = max(c["max_um"], round(1000 * mm))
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
                                "within",
                                "above",
                                "infeasible",
                                "min_um",
                                "max_um",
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
    folders = (root / BLIND[0][0], root / BLIND[2][0], root / "role_num_solutions")
    for a, b in zip(*reports, strict=True):
        if (
            any(a[k] != b[k] for k in ("rank", *LABELS))
            or a["input"][-1] != b["input"][-1]
            or a["input"][0] != b["input"][0]
            or a["input"][-2] != b["input"][2]
        ):
            raise ValueError("Different initial projection")
        scores = {}
        for s in ALL:
            p, q = a["scores"][s], b["scores"][s]
            if any(p[m] != q[m] for m in p.keys() & q.keys()):
                raise ValueError("Changed controls")
            scores[s] = {**p, **q}
        i = a["rank"]
        records = [
            checked(folder, {f"case_{i:03d}.json": b["input"][j]}, i)
            for folder, j in zip(folders, (0, 2, 5), strict=True)
        ]
        measure(*records, scores)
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
