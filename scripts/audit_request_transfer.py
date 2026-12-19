"""Measure the two receiver tests on identical archived drawings."""

import argparse
from collections import Counter
from pathlib import Path

from check_contour_overlap import GRADE
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_contour_amounts import ARMS, LOCK, METHODS
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_rule_recovery import agreement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

SPEC = Path("docs/request-transfer-audit.md")
STAGES = ("incomplete", "wrong", "self", "transfer", "cut", "check", "match", "joint")
CAUSES = ("role", "amount", "own", "gap")
EVENTS = ("new_full", "lost_joint", "lost_verified")


def solution(item, plans, k):
    owner = plans["owners"].get(k, k)
    if owner in plans["solutions"]:
        v = plans["solutions"][owner]
    else:
        variants = item["variants"]
        v = variants[owner]
        if "owner" in v:
            v = variants[v["owner"]]
    if v["status"] != "ok":
        raise ValueError("Missing stored projection")
    return v


def sign_test(kind, p, t, x, y):
    c = int(kind == "ease")
    own = x / (p + c) - y
    shift = x * (p - t) / ((p + c) * (t + c))
    target = own + shift
    if kind == "ease":
        return max(0, own, y - x), max(0, target, y - x), own, shift
    if kind != "gather":
        raise ValueError("Not directed")
    return abs(own), abs(target), own, shift


def trace(q, op, target):
    kind, donor, t, r = target
    a, b = op[1:3]
    u, v = (b, a) if donor is not None and tuple(donor) == tuple(b) else (a, b)
    if donor is not None and tuple(u) != tuple(donor):
        raise ValueError("Bad physical donor")
    hit = agreement(kind, t, r, op, tuple(u))
    own = residual(q, op)
    ref = residual(q, [kind, u, v] if donor is None else [kind, u, v, t])
    z = {
        "op": op,
        "kind": kind,
        "correct": int(hit.get("three", 0)),
        "side": int(hit.get("side", 0)),
        "own": own,
        "ref": ref,
    }
    if z["side"] and kind != "seam_equal":
        x, y = (q.edge(tuple(e)).length() for e in (u, v))
        a0, b0, raw, diff = sign_test(kind, op[3], t, x, y)
        if max(abs(own - a0), abs(ref - b0)) > 1e-7:
            raise ValueError("Receiver decomposition failed")
        z.update(signed=raw, shift=diff)
    if ref > 3:
        z["cause"] = (
            "role"
            if not z["side"]
            else "amount"
            if not z["correct"]
            else "own"
            if own > 3
            else "gap"
        )
    return z


def stage(s, ref_ok):
    for name, fail in (
        ("incomplete", not s["complete"]),
        ("wrong", not s["full_rule"]),
        ("self", not s["own"]),
        ("transfer", not ref_ok),
        ("cut", s["t1_fail"]),
        ("check", not s["t2"]),
        ("match", not s["verified"]),
    ):
        if fail:
            return name
    return "joint"


def replay(p, answer, v, s):
    q = p.copy()
    for k, panel in q.panels.items():
        panel.vertices[:] = v["vertices"][k]
        panel.sync_edges()
    edges = {}
    for op in v["operations"]:
        key = compact(pair(*op[1:3]))
        if key in edges:
            raise ValueError("Repeated seam")
        edges[key] = trace(q, op, answer[key])
    ref_ok = all(z["ref"] <= 3 for z in edges.values())
    if (
        edges.keys() != answer.keys()
        or any(sum(e[k] for e in edges.values()) != s[k] for k in ("correct", "side"))
        or all(e["own"] <= 3 for e in edges.values()) != bool(s["own"])
        or (not ref_ok and s["verified"])
    ):
        raise ValueError("Different independent score")
    return {"edges": edges, "stage": stage(s, ref_ok)}


def events(cur, base):
    return {
        "new_full": cur["full_rule"] > base["full_rule"],
        "lost_joint": cur["joint"] < base["joint"],
        "lost_verified": cur["verified"] < base["verified"],
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing inputs")
    cascade = []
    tails = []
    effects = []
    for k in METHODS:
        st = Counter()
        counts = Counter()
        for r in rows:
            x = r["runs"][k]
            st[x["stage"]] += 1
            for e in x["edges"].values():
                if "cause" in e:
                    counts[e["cause"]] += 1
                    if e["cause"] == "gap":
                        counts[e["kind"]] += 1
                        counts["near"] += int(e["own"] >= 2.98)
        cascade.append({"method": k, **{s: st[s] for s in STAGES}})
        tails.append(
            {"method": k, **{f: counts[f] for f in (*CAUSES, "ease", "gather", "near")}}
        )
    for k in ARMS:
        base = k.split("_")[0]
        for flag in EVENTS:
            c = Counter()
            for r in rows:
                s = r["scores"][k]
                if not events(s, r["scores"][base])[flag]:
                    continue
                c["n"] += 1
                x = r["runs"][k]
                c[x["stage"]] += 1
                c["cut_any"] += s["t1_fail"]
                c["check_any"] += 1 - s["t2"]
                c["self_any"] += 1 - s["own"]
                c["wrong_any"] += 1 - s["full_rule"]
                for name, e in x["edges"].items():
                    prior = r["runs"][base]["edges"][name]
                    if "cause" in e:
                        c[e["cause"]] += 1
                        if prior["ref"] <= 3:
                            c["changed" if e["op"] != prior["op"] else "same"] += 1
            effects.append(
                {
                    "method": k,
                    "event": flag,
                    **{
                        f: c[f]
                        for f in (
                            "n",
                            *STAGES,
                            "cut_any",
                            "check_any",
                            "self_any",
                            "wrong_any",
                            *CAUSES,
                            "changed",
                            "same",
                        )
                    },
                }
            )
    return {
        "relay_stages.csv": cascade,
        "relay_causes.csv": tails,
        "relay_events.csv": effects,
    }


def run(val, draw, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    plans = root / "plans"
    grade = root / "grade"
    _, sf = inputs(grade, "all", "grade_contour_amounts")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    _, idx = inputs(plans, "all", "project_contour_amounts")
    if (
        digest(grade / "all/done.json") != GRADE
        or digest(draw / "all/done.json") != DRAW
        or digest(plans / "all/done.json") != LOCK
    ):
        raise ValueError("Different archive")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "helpers": signature(
            (
                "grade_contour_amounts",
                "paired_program_peers",
                "program_peer_tables",
                "project_stitch_addresses",
                "score_rule_recovery",
                "score_stitch_program",
                "solve_local_seam_graph",
                "repair_rectangular_panels",
            )
        ),
        "grading": GRADE,
        "draw": DRAW,
        "predictions": LOCK,
    }
    out = root / "relay"
    if published:
        meta, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        if meta != stamp or any(
            render(v) != path.read_bytes()
            for k, v in tables(rows).items()
            for path in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different table")
        print("Transfer audit verified")
        return
    cases, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        d = checked(draw, df, i)
        pred = checked(plans, idx, i)
        old = checked(grade, sf, i)
        if (
            d["design"] != cases[i - 1]["design_id"]
            or pred["key"] != old["key"]
            or pred["input"] != df[name]
            or old["input"][-1] != idx[name]
        ):
            raise ValueError("Wrong source")
        req = old["requests"]
        p = parse_output(texts["program"][i - 1], "program")[0] if req else None
        scores = old["scores"]
        result = {}
        for k in METHODS:
            if req:
                result[k] = replay(
                    p, req, solution(d["drawings"]["program"], pred, k), scores[k]
                )
            else:
                result[k] = {"edges": {}, "stage": "incomplete"}
            if (result[k]["stage"] == "joint") != bool(scores[k]["joint"]) or bool(
                req
            ) != bool(scores[k]["complete"]):
                raise ValueError("Different grade")
        return {
            "input": [df[name], sf[name], idx[name]],
            "runs": result,
            "scores": scores,
        }

    archive(out, stamp, first, evaluate, tables)
    part = "first" if first else "all"
    for p in sorted((out / part).glob("*.csv")):
        print(p.name, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
