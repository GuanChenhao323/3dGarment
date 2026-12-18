"""Check fixed-amount sensitivity on sealed development outputs without rematching."""

import argparse
from pathlib import Path

import numpy as np
from bridge_bundle_consensus import VERIFY
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from free_boundary_lengths import restore
from marginal_draw import seal
from paired8_transfer import ARMS, PARENTS, load_sources, reconstruct
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from summarize_visual_mates import interval
from trace_ease_sources import PLAN, tests

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

LOCAL = ("separate", "no_ease", "program")
FILES = {
    "ease_origins": "trace_ease_sources",
    "consensus_verification": "verify_bundle_consensus",
    "consensus_projection": "execute_bundle_consensus",
}
TESTS = ("original", "explicit", "all")
ENDS = ("t2", "verified", "joint")


def direct(a, b, ga, gb, t):
    _kind, first, _u, _ = t
    if first not in (tuple(ga), tuple(gb)):
        raise ValueError("Lost side")
    return (a, b) if first == tuple(ga) else (b, a)


def trace(p, links, truth, ease):
    used = set()
    bad = set()
    checks = {}
    for i, (s, t) in enumerate(zip(p.stitches, links, strict=True)):
        if i != t["stitch"]:
            raise ValueError("Wrong index")
        if t["source"] == "unmatched":
            continue
        ga, gb = t["gt"]
        k = pair(ga, gb)
        x = truth[k]
        role, first, u, _ = x
        if t["source"] != "gt_match" or t["type"] != role or k in used:
            raise ValueError("Invalid mapping")
        used.add(k)
        a, b = direct(s.a, s.b, ga, gb, x)
        la, lb = p.edge(tuple(a)).length(), p.edge(tuple(b)).length()
        if seam_line_residual(role, la, lb, u) > 3:
            bad.add(i)
        if role == "ease":
            e = ease[k]
            if first != tuple(e["a"]) or e["u"] != u:
                raise ValueError("Wrong ease pointer")
            checks[i] = {"source": e["source"], "pass": tests(la, lb, u), "u": u}
    return checks, bad, len(used)


def measure(p, links, truth, ease, v, raw=False):
    checks, bad, n = trace(p, links, truth, ease)
    if n != int(v["matched"]) or int(v["complete"]) != int(
        0 < n == len(truth) == len(links)
    ):
        raise ValueError("Match count drift")
    verified = (
        int(v["strict"]) * (1 - int(v["t1_fail"])) * int(not bad)
        if raw
        else v["verified"]
    )
    if (not raw and len(bad) != v["over"]) or (verified and bad):
        raise ValueError("Residual drift")
    return {
        "t2": int(v["t2"]),
        "verified": verified,
        "joint": 0 if raw else v["joint"],
        "checks": checks,
    }


def empty():
    return {"t2": 0, "verified": 0, "joint": 0, "checks": {}}


def analyze(i, ref, texts, draw, grade, raw, src, g, d):
    truth = expected(*reference(ref))
    ease = {pair(e["a"], e["b"]): e for e in src["ease"]}
    if len(truth) != src["n"] or ease.keys() != {
        k for k, v in truth.items() if v[0] == "ease"
    }:
        raise ValueError("Reference mismatch")
    out = {}
    bases = {}
    for method in ARMS:
        arm, policy = method.split("_")
        israw = policy == "raw"
        v = raw[i, arm] if israw else grade["results"][method]
        if not int(v["t2"]):
            if not israw and (v["verified"] or v["joint"]):
                raise ValueError("Unreported verification")
            out[method] = empty()
            continue
        if arm not in bases:
            bases[arm] = parse_output(texts[arm][i - 1], arm)[0]
        p, _ = reconstruct(bases[arm], draw["drawings"][arm]["variants"], policy)
        out[method] = measure(p, grade["proof"][arm]["initial"], truth, ease, v, israw)
    for k in LOCAL:
        r = d["entries"][d["owners"][k]]
        obj = parse_output(compact(r["drawing"]["geometry"]), "geometry")[0]
        p = restore(obj, **r["solution"]["step"])
        v = g["scores"]["final"][k]
        if not v["valid"]:
            raise ValueError("Unexpected failure")
        out[k] = measure(p, g["proof"][k]["initial"]["correspondence"], truth, ease, v)
    lost = []
    if out["separate"]["verified"] and not out["program"]["verified"]:
        if (
            g["proof"]["separate"]["initial"]["correspondence"]
            != g["proof"]["program"]["initial"]["correspondence"]
        ):
            raise ValueError("Changed loss mapping")
        for j, e in out["program"]["checks"].items():
            if not e["pass"][0]:
                lost.append(
                    {
                        "source": e["source"],
                        "before": out["separate"]["checks"][j]["pass"],
                        "after": e["pass"],
                    }
                )
        if len(lost) != g["scores"]["final"]["program"]["over"]:
            raise ValueError("Changed loss attribution")
    return {"scores": out, "lost": lost}


def restrict(z, mode):
    use = [v for v in z["checks"].values() if mode in ("all", v["source"])]
    changed = any(not v["pass"][1] for v in use)
    return {k: z[k] * (not changed) for k in ENDS} | {
        "exposed_" + k: z[k] * bool(use) for k in ENDS
    }


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Wrong cohort")
    scores = []
    pairs = []
    losses = [r for r in rows if r["lost"]]
    if len(losses) != 2 or sum(len(r["lost"]) for r in losses) != 3:
        raise ValueError("Missing losses")
    methods = (*ARMS, *LOCAL)
    for mode in TESTS:
        status = {}
        for i, k in enumerate(methods):
            col = [restrict(r["scores"][k], mode) for r in rows]
            status[k] = col
            agg = {f: sum(z[f] for z in col) for f in col[0]}
            if mode == "original" and (
                agg["verified"] != (*PARENTS, 115, 114, 113)[i]
                or agg["t2"] != (80, 102, 109, 83, 96, 104, 108, 179, 178, 177)[i]
            ):
                raise ValueError("Baseline mismatch " + k)
            if k.endswith("_raw"):
                agg.update(joint=-1, exposed_joint=-1)
            scores.append({"scenario": mode, "arm": k, "n": len(rows), **agg})
        for right in ("geometry_raw", "geometry_procedure"):
            left = "program_emitted"
            keys = ENDS[:2] if right.endswith("_raw") else ENDS
            delta = np.array(
                [
                    [a[f] - b[f] for f in keys]
                    for a, b in zip(status[left], status[right], strict=True)
                ]
            )
            for f, x, (mid, lo, hi) in zip(keys, delta.T, interval(delta), strict=True):
                pairs.append(
                    {
                        "scenario": mode,
                        "control": right,
                        "metric": f,
                        "gain": int((x > 0).sum()),
                        "loss": int((x < 0).sum()),
                        "mean_ppm": int(mid),
                        "lo_ppm": int(lo),
                        "hi_ppm": int(hi),
                    }
                )
    events = [e for r in losses for e in r["lost"]]
    return {
        "ease_scenarios.csv": scores,
        "ease_scenario_pairs.csv": pairs,
        "ease_scenario_losses.csv": [
            {
                "scenario": mode,
                "designs": len(losses),
                "seams": len(events),
                "tested": sum(mode in ("all", e["source"]) for e in events),
                "base_seams_passing": sum(
                    e["before"][int(mode in ("all", e["source"]))] for e in events
                ),
                "program_seams_passing": sum(
                    e["after"][int(mode in ("all", e["source"]))] for e in events
                ),
                "base_verified": sum(
                    restrict(r["scores"]["separate"], mode)["verified"] for r in losses
                ),
            }
            for mode in TESTS
        ],
    }


def run(root, val, adr, refs, paired, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, v, d = [p[0] for p in src.values()]
    if not (
        h["ease_origins"]
        == "efb00f0129d2a9d38ebe267e7e4ad0f90e142b42f298a13ef5912cf4eb24d00a"
        and digest(val / "grade/scores.csv")
        == "d3b029f102f9da49e40163429f993a9338f78fa3532958581e3ea6a8b5d2345e"
        and h["consensus_verification"] == VERIFY
        and v["sources"]["consensus_projection"] == h["consensus_projection"]
        and m["refs"] == digest(refs)
        and m["paired"] == d["paired"] == digest(paired / "paired.json")
        and digest(val.parent / "paired" / "paired.json")
        == "93d80ffbb0d6e70f1810ef5a8635fc8f828a1ef49442b606e014d9ec348db759"
        and digest(paired / "geometry.val.jsonl")
        == digest(val.parent / "paired/geometry.val.jsonl")
        == "d69f60c5fab8e9bc36aa9806ced52b777949ff453c0bb4ffb538affca6be8a3b"
        and m["plan"] == digest(PLAN)
        and all(
            digest(Path("sewable") / (k + ".py")) == x for k, x in m["modules"].items()
        )
    ):
        raise ValueError("Different declarations")
    hashes, get, raw, cases, texts, refs_all = load_sources(val, adr, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "models": hashes,
        "raw": digest(val / "grade/scores.csv"),
        "plan": m["plan"],
        "helpers": {
            **m["helpers"],
            **v["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "paired8_transfer",
                    "free_boundary_lengths",
                    "bridge_bundle_consensus",
                    "cross_generator_coverage",
                    "paired_endpoint",
                    "grade_stitch_addresses",
                    "project_stitch_addresses",
                    "score_rule_recovery",
                    "summarize_visual_mates",
                )
            ),
        },
    }
    out = root / "ease_sensitivity"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Report drift")
        print("Verified ease sensitivity")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        e, g, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        a, b, z = get(i)
        ref = refs_all[i - 1]
        if g["input"]["consensus_projection"] != sig["consensus_projection"] or any(
            cases[i - 1][k] != ref[k] for k in ("garment_id", "design_id", "images")
        ):
            raise ValueError("Unpaired case")
        result = analyze(i, ref, texts, a, b, raw, e, g, d)
        rows.append({"rank": i, "input": {**sig, **z}, **result})
        if i % 100 == 0:
            print("measured", i, flush=True)
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs", "paired"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
