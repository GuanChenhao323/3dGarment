"""Grade action-only rule readouts against independent references."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from action_lookup import METHODS as NEW
from check_run_transfer import same_role
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, RULES, evaluate
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

KNOWN = ("post", "separate", "measured")
METHODS = KNOWN + NEW
LOCAL = (
    "eligible",
    "critical",
    "run_matched",
    "roles",
    "solved",
    "all_solved",
    "eligible_verified",
    "same_separate",
    "eligible_same",
    "gain",
    "lost_gain",
    "retained",
    "new_gain",
    "disagree",
    "amount_only",
)


def runs(p, truth, entry, groups, total):
    pred = {pair(*o[1:3]): o for o in entry["ops"]}
    sol = entry["solution"]
    q = restore(p, **sol["step"]) if sol["status"] == "ok" else None
    if q is not None and displacement(p, q) > 10.00001:
        raise ValueError("Over budget")
    proof = []
    matched = roles = solved = 0
    for g in groups:
        keys = [pair(*k) for k in g["mapped"]]
        full = len(keys) == len(g["keys"])
        correct = full and all(same_role(pred[k], truth[k]) for k in keys)
        errors = [residual(q, truth[k]) for k in keys] if q is not None else []
        matched += int(full)
        roles += int(correct)
        solved += int(full and q is not None and all(e <= 3 for e in errors))
        proof.append({"keys": keys, "correct": correct, "errors": errors})
    return {
        "run_matched": matched,
        "roles": roles,
        "solved": solved,
        "all_solved": int(0 < total == solved),
    }, proof


def case(ref, v, c, b, g, a, l):
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    d = v["drafts"]["free"]["drawing"]
    ok = d["status"] == "ok"
    if ok != (l["stream"] is not None):
        raise ValueError("Lost rejected design")
    exact = int(ok and contour_key(*structure(d["geometry"])) == target)
    total = a["values"]["separate"]["critical"]
    groups = [z for z in a["proof"] if z["method"] == "separate"]
    if len(groups) != (total if ok else 0):
        raise ValueError("Missing groups")
    p = parse_output(compact(d["geometry"]), "geometry")[0] if ok and total else None
    truth = (
        {pair(*o[1:3]): o for o in b["proof"]["free"]["initial"]["ops"]} if p else {}
    )
    entries = {m: c["entries"][c["owners"][m]] for m in KNOWN}
    scores = {m: {k: g["scores"][m][k] for k in FIELDS} for m in KNOWN}
    entries.update(l["entries"])
    proof = {}
    cache = {compact(entries[m]["solution"]): m for m in KNOWN}
    for m in NEW:
        owner = l["owners"][m]
        e = entries[owner]
        entries[m] = e
        sol = e["solution"]
        key = compact(sol)
        if key not in cache:
            res, tr = evaluate(
                ref,
                target,
                reference(ref),
                {"drawing": d, "solutions": dict.fromkeys(RULES, sol)},
                exact,
            )
            if compact(tr["initial"]) != compact(b["proof"]["free"]["initial"]):
                raise ValueError("Changed correspondence")
            scores[m] = {k: res["program"][k] for k in FIELDS}
            proof[m] = {"rematch": tr["program"]}
            cache[key] = m
        else:
            scores[m] = scores[cache[key]].copy()
            proof[m] = {"owner": cache[key]}
    sep = entries["separate"]["ops"]
    base = scores["post"]["verified"]
    win = scores["separate"]["verified"] and not base
    for m in METHODS:
        e = entries[m]
        z = scores[m]
        values, details = (
            runs(p, truth, e, groups, total)
            if p
            else (
                dict.fromkeys(("run_matched", "roles", "solved", "all_solved"), 0),
                [],
            )
        )
        if m in KNOWN:
            old = a["values"][m]
            if any(
                old["matched" if k == "run_matched" else k] != x
                for k, x in values.items()
            ):
                raise ValueError("Changed local score")
        proof.setdefault(m, {})["groups"] = details
        same = int(ok and sep == e["ops"])
        gain = int(z["verified"] and not base)
        diffs = [(u, w) for u, w in zip(sep, e["ops"], strict=True) if u != w]
        z.update(
            values,
            eligible=int(total > 0),
            critical=total,
            eligible_verified=int(total > 0) * z["verified"],
            same_separate=same,
            eligible_same=int(total > 0) * same,
            gain=gain,
            lost_gain=int(win and not gain),
            retained=int(win and gain),
            new_gain=int(gain and not win),
            disagree=len(diffs),
            amount_only=sum(same_role(u, w) for u, w in diffs),
        )
    return {
        "graph": hashlib.sha256(repr(target).encode()).hexdigest(),
        "scores": scores,
        "proof": proof,
        **{k: l[k] for k in ("stream", "hits", "count", "n")},
    }


def stats(rows):
    result = {
        "designs": len(rows),
        "drawn": sum(r["stream"] is not None for r in rows),
        "exact_hit": sum(r["count"] > 0 for r in rows),
        "local_hit": sum(r["hits"] for r in rows),
        "seams": sum(r["n"] for r in rows),
        "unseen_ref": sum(r["unseen"] for r in rows),
    }
    for k in ("graph", "stream"):
        counts = Counter(r[k] for r in rows if r[k] is not None)
        result[k + "_distinct"] = len(counts)
        result[k + "_max"] = max(counts.values(), default=0)
    return result


def report(rows, first):
    table = []
    tests = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in METHODS:
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **aggregate([r["scores"][m] for r in group], FIELDS + LOCAL),
                }
            )
        if first or tag not in ("total", "unseen"):
            continue
        for a, b in (
            ("separate", "backoff"),
            ("measured", "backoff"),
            ("backoff", "post"),
            ("local", "post"),
            ("exact", "post"),
        ):
            keys = METRICS + ("over",)
            delta = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in keys
                    ]
                    for r in group
                ]
            )
            for k, col, ci in zip(keys, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, k, col, ci))
    buckets = []
    for tag, g in [
        ("all", rows),
        ("conflict", [r for r in rows if r["scores"]["separate"]["eligible"]]),
        ("gain", [r for r in rows if r["scores"]["separate"]["gain"]]),
    ]:
        buckets.append({"subset": tag, "n": len(rows), **stats(g)})
    return {
        "lookup.csv": table,
        "support.csv": buckets,
        **({"pairs.csv": tests} if tests else {}),
    }


def run(paired, refs, vec, common, base, grade, transfer, projection, out, first):
    roots = [vec, common, base, grade, transfer, projection]
    names = (
        "draw_panel_vectors",
        "project_common_start",
        "grade_panel_vectors",
        "grade_common_start",
        "check_run_transfer",
        "project_action_lookup",
    )
    part = "first" if first else "all"
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    protocols = [digest(p / "protocol.json") for p in roots]
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[5]["paired"] != digest(paired / "paired.json")
        or meta[5]["inputs"][1:] != meta[1]["inputs"] + [hashes[1]]
        or meta[4]["inputs"][1:] != [hashes[j] for j in (0, 2, 1)]
        or [meta[3]["inputs"][j] for j in (0, 2, 3)] != protocols[:3]
        or any(meta[j]["refs"] != digest(refs) for j in (2, 3, 4))
    ):
        raise ValueError("Different experiment")
    _, pilot = inputs(projection, "first", names[-1])
    if len(pilot) != 8 or any(locks[-1][k] != h for k, h in pilot.items()):
        raise ValueError("Different pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **{k: v for a in meta for k, v in a["helpers"].items()},
                **signature(
                    (
                        *names,
                        "grade_direct_control",
                        "score_joint_runs",
                        "score_live_address",
                        "grade_port_stream",
                    )
                ),
            },
            "inputs": hashes,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        v, c, b, g, a, l = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            l["input"][1:] != c["input"] + [hh[1]]
            or a["input"][1:] != [hh[j] for j in (0, 2, 1)]
            or g["input"][:4] != c["input"] + [hh[1], hh[2]]
            or b["input"] != hh[0]
        ):
            raise ValueError("Changed case")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            **{k: g[k] for k in ("population", "unseen", "novel")},
            **case(ref, v, c, b, g, a, l),
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500):
        raise ValueError("Incomplete")
    finish(out, part, files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "vec",
        "common",
        "base",
        "grade",
        "transfer",
        "projection",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
