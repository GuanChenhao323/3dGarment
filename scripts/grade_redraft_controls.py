"""Compare rule sources on the same two generated drawings and cross their choices."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_paired_redraft import METRICS, TEST, get, totals
from grade_redraft_ties import GRADE
from paired_program_peers import archive
from predict_stitch_program import digest
from seam_fragments import signature
from select_redraft_controls import ARMS, PROTOCOL, RULES, select
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import LOOK

SELECTION = "c3b5e18939d509d78cf86da86de6598ac884faa6b955b9818945919f02544bc3"
TIEGRADE = "7affc288216a129c8e66fef5fe78a95c70dc9ea52b6307052b190245d84434a9"
CROSS = (
    ("procedure", "measured"),
    ("measured", "procedure"),
    ("native", "procedure"),
    ("procedure", "native"),
)
PAIRS = (
    ("procedure", "measured"),
    ("procedure", "equal"),
    ("measured", "equal"),
    ("native", "procedure"),
    ("native", "equal"),
    ("native", "measured"),
    ("procedure_on_measured", "measured"),
    ("procedure", "measured_on_procedure"),
    ("native_on_procedure", "procedure"),
    ("native", "procedure_on_native"),
    ("geometry_procedure", "geometry_length"),
    ("program_procedure", "program_length"),
)


def key(k, i):
    return ARMS[i] + "_" + RULES[k][i]


def policies(states):
    idx = {k: select(states[key(k, 0)], states[key(k, 1)]) for k in RULES}
    names = {k: key(k, i) for k, i in idx.items()}
    names.update({k + "_on_" + b: key(k, idx[b]) for k, b in CROSS})
    names.update({k: k for k in states})
    return idx, names


def one(s, g, t, prior, source):
    if not (
        source[1] == prior["input"][1]
        and s["input"] == [prior["input"][0], prior["input"][2]]
        and source[3] == t["input"][1]
        and g["input"] == s["input"][0]
    ):
        raise ValueError("Different generated drawings")
    idx, names = policies(s["states"])
    if s["choices"] != idx:
        raise ValueError("Changed routing")
    scores = {}
    for name, state in s["states"].items():
        r = g["results"][name]
        if state["usable"]:
            if (
                r["ok"] + r["no_match"] != 1
                or r["own"] != state["own"]
                or r["own_bad"] != state["bad"]
                or r["t1_fail"] != (state["t1"] == "fail")
            ):
                raise ValueError("Changed eligibility")
        elif r[state["status"]] != 1:
            raise ValueError("Uncounted failure")
        scores[name] = {
            **{m: r[m] for m in METRICS},
            "accepted": int(state["accepted"]),
        }
    for k, prev in (("native", "native_min"), ("procedure", "lookup_min")):
        if idx[k] != (t["choices"][prev] != "G") or scores[names[k]] != get(t, prev):
            raise ValueError("Previously observed score changed")
    return {
        "input": source,
        "scores": scores,
        "choices": names,
        **{k: t[k] for k in ("group", "unseen", "novel")},
    }


def contrasts(rows):
    keys = [(a, b, m) for a, b in PAIRS for m in TEST]
    delta = np.array(
        [
            [
                (get(r, a)[m] - get(r, b)[m]) / (1e6 if m.endswith("_ppm") else 1)
                for a, b, m in keys
            ]
            for r in rows
        ]
    )
    groups = cluster([r["group"] for r in rows], delta)
    out = []
    for (a, b, m), v, (avg, lo, hi), g in zip(
        keys, delta.T, interval(delta), groups, strict=True
    ):
        if g["groups"] != 325 or g["delta_ppm"] != avg:
            raise ValueError("Group mismatch")
        out.append(
            {
                "method": a,
                "control": b,
                "metric": m,
                "higher": int(sum(v > 0)),
                "lower": int(sum(v < 0)),
                "delta_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
                "group_lo": g["lo_ppm"],
                "group_hi": g["hi_ppm"],
            }
        )
    return out


def gate(d, pairs):
    p, m = d["procedure"], d["measured"]
    bounds = {
        v["metric"]: min(v["lo_ppm"], v["group_lo"])
        for v in pairs
        if (v["method"], v["control"]) == PAIRS[0]
    }
    measured = d["procedure_on_measured"]["verified"] - m["verified"]
    procedure = p["verified"] - d["measured_on_procedure"]["verified"]
    guard = (
        p["t1_fail"] <= m["t1_fail"]
        and min(p[k] - m[k] for k in ("iou_ppm", "f1_ppm")) >= -5000
    )
    return {
        "verified_lower": bounds["verified"],
        "joint_lower": bounds["joint"],
        "guard": int(guard),
        "on_measured": measured,
        "on_procedure": procedure,
        "positive_both": int(min(measured, procedure) > 0),
        "advance": int(guard and min(bounds["verified"], bounds["joint"]) > 0),
    }


def tables(rows):
    scores = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sel = [r for r in rows if tag == "all" or r[tag]]
        if len(sel) != n:
            raise ValueError("Missing cases")
        for k in rows[0]["choices"]:
            v = totals(sel, tag, k)
            v["program"] = sum(r["choices"][k].startswith("program_") for r in sel)
            scores.append(v)
    d = {r["method"]: r for r in scores if r["support"] == "all"}
    for a, b in CROSS:
        if any(
            r["choices"][a + "_on_" + b].split("_")[0] != r["choices"][b].split("_")[0]
            for r in rows
        ):
            raise ValueError("Different proposal")
    pairs = contrasts(rows)
    return {
        "rule_source_scores.csv": scores,
        "rule_source_pairs.csv": pairs,
        "rule_source_gate.csv": [gate(d, pairs)],
    }


def run(lookup, root, first, published):
    sources = [
        (root / "redraft_rules", "select_redraft_controls", SELECTION),
        (lookup, "grade_stitch_addresses", LOOK),
        (root / "redraft_motion_grade", "grade_redraft_ties", TIEGRADE),
        (root / "redraft_grade", "grade_paired_redraft", GRADE),
    ]
    files = []
    for folder, code, h in sources:
        if digest(folder / "all/done.json") != h:
            raise ValueError("Changed input")
        meta, f = inputs(folder, "all", code)
        if h == SELECTION and meta["plan"] != digest(PROTOCOL):
            raise ValueError("Changed protocol")
        files.append(f)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "inputs": [h for _, _, h in sources],
        "plan": digest(PROTOCOL),
        "helpers": signature(
            (
                "select_redraft_controls",
                "grade_paired_redraft",
                "grade_redraft_ties",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "compare_vertex_transfer",
                "draw_port_stream",
                "check_plan_evidence",
                "paired_program_peers",
            )
        ),
    }
    out = root / "redraft_rules_grade"

    def evaluate(i, name):
        return one(
            *(
                checked(folder, f, i)
                for (folder, _, _), f in zip(sources, files, strict=True)
            ),
            [f[name] for f in files],
        )

    if published:
        old, df = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, df, i) for i in range(1, 501)]
        if old != stamp or any(
            r
            != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **evaluate(i, f"case_{i:03d}.json"),
            }
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Evidence changed")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Changed summary")
        print("Verified rule sources and fixed-drawing crosses")
        return
    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
