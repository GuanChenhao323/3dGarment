"""Separate the structural and request effects of delayed operation selection."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT, diagnostic
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from pool_boundary_roles import BASE, HOSTS, SOURCES, SPEC
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

GRADE = "9b2a71058380696bc8d953e5c4eab0c1a792f5de16f6942fba4e8dd67ee14c6d"
AUDIT = "ac43e5416b9e4e2edef420956857da9419fb369e64dd6cf7fd38d5fc324396eb"


def assess(v, truth):
    if "failure" not in v:
        return diagnostic(v, truth)
    blank = diagnostic({}, truth)
    if "mode" in v:
        blank["mode"] = diagnostic({**v, "operations": v["mode"]}, truth)["mode"]
    return blank


def evaluate(row, base, old, audit, ref):
    truth = expected(*reference(ref))
    target = structure(json.loads(ref["geometry_text"]))
    reports = {}
    plans = base["plans"]
    for source in SOURCES:
        for host in HOSTS:
            method = source + "_" + host
            v = row[source][host]
            if host != "pooled":
                key = source + "_loose" if host == "loose" else "latent"
                if any(v.get(k) != plans[key].get(k) for k in ("actions", "picks")):
                    raise ValueError("Changed host")
                if host == "loose" and (
                    ("failure" in v) != (audit[source]["status"] != "possible")
                ):
                    raise ValueError("Inconsistent feasibility")
            tally_row = tally(v, target, plans["joint"]["actions"])
            if host != "pooled" and any(
                tally_row[k] != old["scores"][key][k] for k in METRICS
            ):
                raise ValueError("Different structural verdict")
            r = assess(v, truth)
            reports[method] = {
                **{k: tally_row[k] for k in METRICS},
                "fail": int("failure" in v),
                "limit": int(v.get("failure") == "limit"),
                **{
                    k: r["operations"][k]
                    for k in ("target", "match", "three", "complete", "full_rule")
                },
                "mode": r["mode"]["full_rule"],
                "mode_three": r["mode"]["three"],
            }
    return dict(
        results=reports,
        base=old["scores"],
        **{k: old[k] for k in ("group", "novel", "unseen")},
    )


def contrasts(r):
    m = r["results"]
    b = r["base"]
    for s in SOURCES:
        for control in (s, s + "_loose", "latent"):
            for k in ("incidence", "oriented", "exact"):
                yield (s + "_pooled", control, k), m[s + "_pooled"][k] - b[control][k]
        yield (
            (s + "_loose", "unconstrained", "full_rule"),
            m[s + "_loose"]["full_rule"] - b[s + "_loose"]["full_rule"],
        )
        for c in ("mode", "shift"):
            yield (
                (s + "_latent", c, "full_rule"),
                m[s + "_latent"]["full_rule"]
                - (
                    m[s + "_latent"]["mode"]
                    if c == "mode"
                    else m[s + "_shift"]["full_rule"]
                ),
            )
    yield (
        ("program_latent", "measured_latent", "full_rule"),
        m["program_latent"]["full_rule"] - m["measured_latent"]["full_rule"],
    )


def tables(rows):
    data = []
    pairs = []
    for label, n in SUPPORT.items():
        g = [r for r in rows if label == "all" or r[label]]
        if len(g) != n:
            raise ValueError("Changed denominator")
        for m, entry in g[0]["results"].items():
            data.append(
                dict(
                    support=label,
                    method=m,
                    n=n,
                    **{k: sum(r["results"][m][k] for r in g) for k in entry},
                )
            )
        diffs = [dict(contrasts(r)) for r in g]
        spec = list(diffs[0])
        matrix = np.array([[r[k] for k in spec] for r in diffs])
        by_group = cluster([r["group"] for r in g], matrix)
        for (m, c, k), col, (d, lo, hi), t in zip(
            spec, matrix.T, interval(matrix), by_group, strict=True
        ):
            if d != t["delta_ppm"]:
                raise ValueError("Inconsistent estimate")
            pairs.append(
                {
                    "support": label,
                    "method": m,
                    "control": c,
                    "metric": k,
                    "n": n,
                    "gain": int((col > 0).sum()),
                    "loss": int((col < 0).sum()),
                    "delta_ppm": int(d),
                    "lo_ppm": int(lo),
                    "hi_ppm": int(hi),
                    "groups": t["groups"],
                    "graph_lo": t["lo_ppm"],
                    "graph_hi": t["hi_ppm"],
                }
            )
    d = {
        (r["method"], r["control"], r["metric"]): r
        for r in pairs
        if r["support"] == "all"
    }

    def change(m, c, k):
        v = d[m, c, k]
        return v["gain"] - v["loss"]

    stats = {
        s: int(
            change(s + "_pooled", s + "_loose", "incidence") >= 10
            and change(s + "_pooled", s + "_loose", "exact") >= 0
        )
        for s in SOURCES
    }
    stats["min_gain"] = min(
        change("program_latent", c, "full_rule")
        for c in ("mode", "shift", "measured_latent")
    )
    stats["draw"] = int(
        stats["min_gain"] >= 5
        and d["program_latent", "measured_latent", "full_rule"]["lo_ppm"] > 0
    )
    return {
        "role_pool_scores.csv": data,
        "role_pool_pairs.csv": pairs,
        "role_pool_decision.csv": [stats],
    }


def run(root, paired, refs, first, published):
    private(root)
    paths = [
        root / s
        for s in (
            "boundary_role_pool",
            "boundary_role_plans",
            "boundary_role_grade",
            "boundary_role_support",
        )
    ]
    srcs = (
        "pool_boundary_roles",
        "plan_boundary_roles",
        "grade_boundary_roles",
        "audit_boundary_roles",
    )
    meta, files = zip(
        *(inputs(p, "all", s) for p, s in zip(paths, srcs, strict=True)), strict=True
    )
    seals = [digest(p / "all/done.json") for p in paths]
    if not (
        seals[1:] == [BASE, GRADE, AUDIT]
        and meta[0]["spec"] == digest(SPEC)
        and meta[0]["plans"] == BASE
        and meta[0]["paired"] == digest(paired / "paired.json")
        and meta[2]["refs"] == digest(refs)
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {**meta[0]["helpers"], **meta[3]["helpers"], **signature(srcs)},
        "inputs": seals,
    }
    out = root / "boundary_role_pool_grade"
    if published:
        before, idx = inputs(out, "all", Path(__file__).stem)
        if before != stamp:
            raise ValueError("Stale grades")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        entries = [checked(p, t, i) for p, t in zip(paths, files, strict=True)]
        if entries[0]["input"] != files[1][name]:
            raise ValueError("Missing link to host")
        row = {
            "rank": i,
            "input": [t[name] for t in files],
            **evaluate(*entries, truth[i - 1]),
        }
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed results")
        rows.append(row)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Changed report")
        print("Verified matched structures, rule scores and late decoding tables")
        return
    seal(out, stamp, rows, first, t)
    for k in t:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
