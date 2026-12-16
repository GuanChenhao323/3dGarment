"""Recover directed allowances without changing the coordinates or original matches."""

import argparse
from pathlib import Path

import numpy as np
from attach_joint_ease import ARMS
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_conditional_links import STRATA
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "draw": "draw_conditional_links",
    "garments": "verify_conditional_links",
    "intent_links": "trace_plan_rules",
    "joint_ease": "attach_joint_ease",
}
PAIRS = (
    ("interval", "ease_count"),
    ("interval", "histogram"),
    ("interval", "measured"),
    ("interval", "categorical"),
    ("interval", "lookup"),
    ("interval", "separate"),
    ("lookup", "separate"),
    ("lookup", "fixed"),
)
METRICS = ("joint", "full_rule")


def evaluate(target, obj, trace, ev, q, codes):
    ops = expand(obj, codes)
    z = score(target, obj["stitches"], ops, trace)
    a = z["all"]
    if a["match"] != ev["matched"] or a["complete"] != ev["complete"]:
        raise ValueError("Mismatched correspondence")
    bad = sum(residual(q, o) > 3 for o in ops)
    own = int(bool(ops) and not bad)
    joint = ev["verified"] * a["full_rule"] * own
    errors = [
        k for k in ("seam_equal", "ease", "gather") if z[k]["target"] != z[k]["three"]
    ]
    return {
        "valid": ev["valid"],
        "verified": ev["verified"],
        "complete": a["complete"],
        "matched": a["match"],
        "correct": a["three"],
        "plain_hits": z["seam_equal"]["three"],
        "ease_hits": z["ease"]["three"],
        "gather_hits": z["gather"]["three"],
        "matched_ease": z["ease"]["match"],
        "ease_pred": z["ease"]["pred"],
        "ease_kind": z["ease"]["kind"],
        "ease_side": z["ease"]["side"],
        "full_side": a["full_side"],
        "full_rule": a["full_rule"],
        "self_pass": own,
        "bad": bad,
        "joint": joint,
        "exact_joint": joint * ev["exact_verified"],
        "ease_only": int(ev["verified"] and errors == ["ease"]),
        "other_error": int(ev["verified"] and bool(errors) and errors != ["ease"]),
        "self_only": int(ev["verified"] and a["full_rule"] and not own),
    }


def grade(d, sig, ref):
    u = d["joint_ease"]
    b = d["draw"]
    g = d["garments"]
    it = d["intent_links"]
    if (
        u["input"] != [b["input"], sig["draw"]]
        or g["input"][0] != sig["draw"]
        or it["input"]["garments"] != sig["garments"]
        or it["input"]["draw"] != sig["draw"]
        or g["tags"] != it["tags"]
    ):
        raise ValueError("Unpaired data")
    k = b["owners"]["joint"]
    entry = b["drawings"][k]["entries"]["separate"]
    ev = g["scores"]["joint"]
    obj = entry["drawing"]["geometry"]
    if (
        not ev["valid"]
        or entry["solution"]["status"] != "ok"
        or u["policies"]["separate"] != entry["rules"]
    ):
        raise ValueError("Frozen 500 outputs changed")
    trace = g["proof"][k]["initial"]["correspondence"]
    q = restore(parse_output(compact(obj), "geometry")[0], **entry["solution"]["step"])
    target = expected(*reference(ref))
    cache = {}
    result = {}
    for m in ARMS:
        codes = u["policies"][m]
        key = compact(codes)
        if key not in cache:
            cache[key] = evaluate(target, obj, trace, ev, q, codes)
        result[m] = cache[key]
    z = result["separate"]
    old = it["results"]["joint"]
    if (
        any(
            z[t] != old[t]
            for t in (
                "joint",
                "self_pass",
                "exact_joint",
                "full_rule",
                "full_side",
                "matched",
                "complete",
                "gather_hits",
            )
        )
        or z["correct"] != old["hits"]
        or z["bad"] != ev["final_bad"]
    ):
        raise ValueError("Cannot reproduce baseline")
    if any(
        r["gather_hits"] != z["gather_hits"] or r["bad"] > z["bad"]
        for r in result.values()
    ):
        raise ValueError("Equality was not relaxed")
    return result


def tables(rows):
    totals = []
    pairs = []
    for tag, n in STRATA.items():
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Dropped designs")
        if not g:
            continue
        for m in ARMS:
            total = {k: sum(s[m][k] for s in g) for k in g[0][m]}
            totals.append(dict(support=tag, method=m, n=len(g), **total))
        for a, b in PAIRS:
            z = np.array([[s[a][k] - s[b][k] for k in METRICS] for s in g])
            for k, col, ci in zip(METRICS, z.T, interval(z), strict=True):
                pairs.append(effect(tag, a, b, k, col, ci))
    return {"scores.csv": totals, "pairs.csv": pairs}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "audit_ease"
    script = Path(__file__).stem
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    m = src["joint_ease"][0]
    t = src["intent_links"][0]
    if not (
        m["plan"] == digest(Path("docs/joint-ease.md"))
        and m["paired"] == t["paired"] == digest(paired / "paired.json")
        and m["sources"]["draw"]
        == t["sources"]["draw"]
        == digest(root / "draw/all/done.json")
        and t["refs"] == digest(refs)
        and t["sources"]["garments"] == digest(root / "garments/all/done.json")
    ):
        raise ValueError("Different cohort")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **t["helpers"],
            **m["helpers"],
            **signature(
                (*SOURCES.values(), "free_boundary_lengths", "solve_local_seam_graph")
            ),
        },
        "paired": m["paired"],
        "sources": {k: digest(root / k / "all/done.json") for k in src},
        "refs": t["refs"],
    }
    if published:
        old, files = inputs(out, "all", script)
        if old != meta:
            raise ValueError("Changed study")
        rows = [checked(out, files, i) for i in range(1, 501)]
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != Path("reports/joint_ease_" + k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("checked 500 records and both tables")
        return
    truth = cohort(paired, refs)
    old = None if first else inputs(out, "first", script)[1]
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        d = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
        scores = grade(d, sig, truth[i - 1])
        rows.append(
            {"rank": i, "input": sig, "tags": d["garments"]["tags"], "scores": scores}
        )
        if i % 100 == 0:
            print("scored", i, flush=True)
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    saved = {}
    h = digest(out / "protocol.json")
    for row in rows:
        i = row["rank"]
        name = f"case_{i:03d}.json"
        row["source"] = h
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, data)
    print(render(data["scores.csv"][:8]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
