"""Summarize paired structural changes and the independent grades of edited Program drawings."""

import argparse
from pathlib import Path

import numpy as np
from audit_swap_contacts import METRICS, ORIGINS, SEL
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_contact_swap import (
    EXEC,
    HOSTS,
    LOOK,
    PLAN,
    PRED,
    PRIOR,
    RADIUS,
    REG,
    RULES,
    STRUCT,
)
from grade_stitch_addresses import KEYS, STATUS
from predict_stitch_program import digest
from select_contact_swap import EDITS
from select_contact_swap import PLAN as SELECTION

LOCK = "93847b49573f6c20be025267e36a72869543ae0fdbe60d89a0e78915beee64a4"
SUPPORT = {
    "all": 500,
    "nonmodal": 303,
    "missing": 220,
    "shared": 135,
    "unseen": 111,
    "novel": 42,
}
F = (
    "complete",
    "t2",
    "strict",
    "verified",
    "own",
    "full_rule",
    "joint",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
B = ("compatible", "incidence", "oriented", "exact")


def graph(r, arm, mode):
    return r["donor"] if mode == "donor" else r["graphs"][arm][mode]


def score(r, m, k="emitted"):
    return r["scores"][r["owners"][m]][k]


def gate(rows):
    def total(m, k):
        return sum(score(r, m)[k] for r in rows)

    def better(m, c, missing=False):
        return sum(
            graph(r, "program", m)["compatible"] - graph(r, "program", c)["compatible"]
            for r in rows
            if not missing or r["missing"]
        )

    z = {f"graph_{k}": better("free", k) for k in ("fixed", "host")}
    z["graph_missing"] = better("free", "host", True)
    for k in ("joint", "verified"):
        for c in ("fixed", "host"):
            z[k + "_" + c] = total("free", k) - total(c, k)
    fidelity = {k: total("free", k) - total("host", k) for k in ("iou_ppm", "f1_ppm")}
    advance = min(z.values()) > 0 and min(fidelity.values()) >= -5000 * len(rows)
    return {
        **z,
        **{k: round(v / len(rows)) for k, v in fidelity.items()},
        "rotate_main": int(min(z["graph_host"], z["graph_fixed"]) > 0),
        "advance": int(advance),
    }


def paired(rows, keys, values):
    delta = np.array([[values(r, *key) for key in keys] for r in rows])
    intervals = cluster([r["group"] for r in rows], delta)
    if any(z["groups"] != 325 for z in intervals):
        raise ValueError("Changed reference groups")
    return [
        {
            "source": a,
            "method": b,
            "baseline": c,
            "metric": d,
            "higher": int(sum(v > 0)),
            "lower": int(sum(v < 0)),
            **s,
        }
        for (a, b, c, d), v, s in zip(keys, delta.T, intervals, strict=True)
    ]


def contrast(r, a, b, c, d):
    if a in HOSTS:
        return graph(r, a, b)[d] - graph(r, a, c)[d]
    if a == "mixed":
        v = score(r, b)[d] - score(r, c)[d]
    else:
        v = score(r, a, b)[d] - score(r, a, c)[d]
    return v / (1e6 if d.endswith("_ppm") else 1)


def transitions(rows):
    out = []
    for c in ("host", "fixed", "rotated"):
        for k in ("compatible", "exact"):
            for sign in (1, -1):
                group = [
                    r
                    for r in rows
                    if graph(r, "program", "free")[k] - graph(r, "program", c)[k]
                    == sign
                ]
                m = "free" if sign == 1 else c
                n = c if sign == 1 else "free"
                out.append(
                    {
                        "baseline": c,
                        "metric": k,
                        "change": sign,
                        "n": len(group),
                        "donor": sum(r["donor"][k] for r in group),
                        "neither_input": sum(
                            not r["donor"][k] and not graph(r, "program", "host")[k]
                            for r in group
                        ),
                        "other": sum(r["nonmodal"] for r in group),
                        "novel": sum(r["novel"] for r in group),
                        "complete": sum(score(r, m)["complete"] for r in group),
                        "verified": sum(score(r, m)["verified"] for r in group),
                        "joint": sum(score(r, m)["joint"] for r in group),
                        "own": sum(score(r, m)["own"] for r in group),
                        "t1_fail": sum(score(r, m)["t1_fail"] for r in group),
                        "exact": sum(graph(r, "program", m)["exact"] for r in group),
                        "other_complete": sum(score(r, n)["complete"] for r in group),
                    }
                )
    return out


def outcomes(rows):
    out = []
    for c in ("host", "fixed", "rotated"):
        for k in ("verified", "joint"):
            for sign in (1, -1):
                g = [r for r in rows if score(r, "free")[k] - score(r, c)[k] == sign]
                m = c if sign == 1 else "free"
                causes = dict.fromkeys(
                    (
                        "rejected",
                        "incompatible",
                        "incomplete",
                        "cut",
                        "t2",
                        "residual",
                        "rematch",
                        "rule",
                        "own",
                    ),
                    0,
                )
                for r in g:
                    v = score(r, m)
                    flags = [
                        v["generation_rejected"]
                        + v["solver_failed"]
                        + v["relation_rejected"],
                        not graph(r, "program", m)["compatible"],
                        not v["complete"],
                        v["t1_fail"],
                        not v["t2"],
                        v["over"],
                        not v["verified"],
                        not v["full_rule"],
                        not v["own"],
                    ]
                    key = next(
                        name for name, test in zip(causes, flags, strict=True) if test
                    )
                    causes[key] += 1
                out.append(
                    {
                        "baseline": c,
                        "metric": k,
                        "change": sign,
                        "n": len(g),
                        "nonmodal": sum(r["nonmodal"] for r in g),
                        **causes,
                    }
                )
    return out


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Incomplete")
    topo = []
    projection = []
    for tag, n in SUPPORT.items():
        subset = [r for r in rows if tag == "all" or r[tag]]
        if len(subset) != n:
            raise ValueError("Wrong denominator")
        for a in HOSTS:
            for m in (*REG, "donor"):
                hits = [graph(r, a, m) for r in subset]
                sums = {
                    k: sum(v.get(k, 0) for v in hits)
                    for k in (
                        *STRUCT,
                        "changed",
                        "contact",
                        "ports",
                        "removed",
                        "added",
                    )
                }
                topo.append({"support": tag, "arm": a, "mode": m, "n": n, **sums})
        for m in REG:
            for k in RULES:
                group = [score(r, m, k) for r in subset]
                if any(sum(s[q] for q in STATUS) != 1 for s in group):
                    raise ValueError("Lost failures")
                total = {q: sum(v[q] for v in group) for q in KEYS}
                for q in ("iou_ppm", "f1_ppm"):
                    total[q] = round(total[q] / n)
                projection.append(
                    {"support": tag, "mode": m, "policy": k, "n": n, **total}
                )
    if [projection[0][k] for k in ("complete", "t2", "verified", "joint")] != [
        126,
        108,
        76,
        64,
    ]:
        raise ValueError("Baseline")
    keys = [
        (a, "free", c, k)
        for a in HOSTS
        for c in ("host", "fixed", "rotated")
        for k in B
    ]
    keys.extend(
        ("mixed", "free", c, k) for c in ("host", "fixed", "rotated") for k in F
    )
    keys.extend(("free", "emitted", c, k) for c in RULES[1:] for k in F)
    return {
        "contact_graphs.csv": topo,
        "contact_execution.csv": projection,
        "contact_pairs.csv": paired(rows, keys, contrast),
        "contact_turnover.csv": transitions(rows),
        "contact_outcomes.csv": outcomes(rows),
        "contact_decision.csv": [gate(rows)],
    }


def verify(root, lookup):
    base = root / "contact_grade"
    if digest(base / "all/done.json") != LOCK:
        raise ValueError("Wrong sealed cohort")
    meta, f = inputs(base, "all", "grade_contact_swap")
    links = [
        (root / "contact_swap", "plan_contact_swap", PRED),
        (root / "contact_execute", "execute_contact_swap", EXEC),
        (root / "gather_radius", "gather_panel_radius", RADIUS),
        (root / "chord_assessment", "grade_chord_reach", PRIOR),
        (lookup, "grade_stitch_addresses", LOOK),
    ]
    if meta["sources"] != [h for _, _, h in links] or meta["plan"] != digest(PLAN):
        raise ValueError("Changed protocol")
    files = []
    for path, code, h in links:
        if digest(path / "all/done.json") != h:
            raise ValueError("Wrong archive")
        files.append(inputs(path, "all", code)[1])
    rows = []
    for i in range(1, 501):
        r = checked(base, f, i)
        if r["input"] != [x[f"case_{i:03d}.json"] for x in files]:
            raise ValueError("Stale design")
        rows.append(r)
    return rows


def selection(r, m, k, actual):
    v = r["select"]["choices"][m][k]
    return score(r, v, actual)


def joint_choices(rows):
    counts = []
    pairs = []
    metrics = ("complete", "t2", "verified", "joint", "iou_ppm", "f1_ppm")
    for m in EDITS:

        def selected(r, k, m=m):
            return r["select"]["choices"][m][k] == m

        for k in RULES:
            picked = [r for r in rows if selected(r, k)]
            for actual in dict.fromkeys([k, "emitted"]):
                seq = [selection(r, m, k, actual) for r in rows]
                data = {
                    d: sum(v[d] for v in seq)
                    for d in (*metrics, "full_rule", "own", "t1_fail")
                }
                for key in ("iou_ppm", "f1_ppm"):
                    data[key] = round(data[key] / len(rows))
                counts.append(
                    {
                        "mode": m,
                        "selector": k,
                        "executed": actual,
                        "picked": len(picked),
                        "fewer": sum(
                            score(r, m, actual)["n_pred"]
                            < score(r, "host", actual)["n_pred"]
                            for r in picked
                        ),
                        "missed": sum(
                            not score(r, m, actual)["verified"] for r in picked
                        ),
                        **data,
                        "oracle_verified": sum(
                            max(score(r, a, actual)["verified"] for a in (m, "host"))
                            for r in rows
                        ),
                        "oracle_joint": sum(
                            max(score(r, a, actual)["joint"] for a in (m, "host"))
                            for r in rows
                        ),
                    }
                )
        keys = [
            (k, d) for k in ("host", "procedure", "length", "equal") for d in metrics
        ]

        def diff(r, k, d, m=m):
            val = selection(r, m, "emitted", "emitted")[d]
            other = (
                score(r, "host")
                if k == "host"
                else selection(r, m, k, "emitted", "emitted")
            )[d]
            return (val - other) / (1e6 if d.endswith("_ppm") else 1)

        delta = np.array([[diff(r, *key) for key in keys] for r in rows])
        intervals = cluster([r["group"] for r in rows], delta)
        for (k, d), v, s in zip(keys, delta.T, intervals, strict=True):
            pairs.append(
                {
                    "mode": m,
                    "control": k,
                    "metric": d,
                    "higher": int(sum(v > 0)),
                    "lower": int(sum(v < 0)),
                    **s,
                }
            )
    return {"contact_choice.csv": counts, "contact_choice_pairs.csv": pairs}


def bounds(rows):
    table = []
    for m in EDITS:
        group = [r for r in rows if r["owners"][m] != "host"]
        for tag, g in (
            ("edited", group),
            (
                "gained_graph",
                [
                    r
                    for r in group
                    if graph(r, "program", m)["compatible"]
                    and not graph(r, "program", "host")["compatible"]
                ],
            ),
            ("complete", [r for r in group if score(r, m)["complete"]]),
        ):
            for origin in (*ORIGINS, "all"):
                events = []
                for r in g:
                    items = r["bound"]["edits"][r["owners"][m]]["counts"]
                    z = {
                        k: sum(
                            v.get(k, 0)
                            for a, v in items.items()
                            if origin in (a, "all")
                        )
                        for k in METRICS
                    }
                    if origin == "all" and (
                        z["total"] != score(r, m)["n_pred"]
                        or z["after"] != score(r, m)["own_bad"]
                    ):
                        raise ValueError("Independent replay mismatch")
                    events.append(z)
                table.append(
                    {
                        "mode": m,
                        "support": tag,
                        "origin": origin,
                        "n": len(g),
                        **{k: sum(z[k] for z in events) for k in METRICS},
                        **{
                            "cases_" + k: sum(z[k] > 0 for z in events)
                            for k in ("total", "before", "excluded", "after")
                        },
                    }
                )
    return {"contact_limits.csv": table}


def join(rows, root):
    refs = []
    for folder, script, h in (
        ("contact_select", "select_contact_swap", SEL),
        ("contact_limits", "audit_swap_contacts", LIMITS),
    ):
        path = root / folder
        if digest(path / "all/done.json") != h:
            raise ValueError("Changed selection")
        meta, f = inputs(path, "all", script)
        if meta["plan"] != digest(SELECTION):
            raise ValueError("Wrong decision")
        refs.append((path, f))
    for r in rows:
        i = r["rank"]
        s, b = [checked(path, f, i) for path, f in refs]
        if not (
            s["input"][:2] == b["input"][:2] == r["input"][:2]
            and b["owners"] == {k: v for k, v in r["owners"].items() if k != "host"}
            and b["input"][2] == refs[0][1][f"case_{i:03d}.json"]
        ):
            raise ValueError("Changed selection inputs")
        for m in EDITS:
            owner = r["owners"][m]
            if owner == "host":
                continue
            for k in RULES:
                z = s["states"][owner][k]
                if z["accepted"] and (
                    not score(r, m, k)["own"] or score(r, m, k)["t1_fail"]
                ):
                    raise ValueError("Self check disagrees")
        r.update(select=s, bound=b)
    return {**bounds(rows), **joint_choices(rows)}


LIMITS = "3362cd083bd0be2ccb0303bf7aa54d3dfd8dbec647bbe93d7431132c30633fc5"


def run(root, lookup, published):
    if not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private archive")
    rows = verify(root, lookup)
    reports = {**tables(rows), **join(rows, root)}
    folder = root / "contact_summary"
    if not published:
        folder.mkdir(exist_ok=True)
    for k, v in reports.items():
        path = folder / k
        data = render(v)
        if not path.exists() and not published:
            with path.open("xb") as f:
                f.write(data)
        if (
            path.read_bytes() != data
            or published
            and (Path("reports") / k).read_bytes() != data
        ):
            raise ValueError("Changed report")
        print(k, digest(path))
    print(reports["contact_decision.csv"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lookup", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
