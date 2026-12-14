"""Independent paired grading of the timing and information in one gather scalar."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_design_scalar import METHODS, plans, scalar
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_port_stream import RULES, evaluate
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

KEYS = (
    "generation_rejected",
    "solver_failed",
    "valid",
    "complete",
    "verified",
    "t2",
    "strict",
    "exact_verified",
    "t1_fail",
    "matched",
    "over",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
)
EXTRA = (
    "full_rule",
    "correct",
    "gather_correct",
    "gather_side",
    "joint",
    "self",
    "self_joint",
    "self_verified",
    "map_changed",
    "stable_verified",
    "free_complete",
    "free_matched",
    "free_over",
    "free_pass",
    "closure_um",
    "moved",
    "solve_um",
    "changed",
)
PAIRS = (
    ("both", "original"),
    ("before", "original"),
    ("after", "original"),
    ("both", "before"),
    ("both", "after"),
    ("both", "shift"),
    ("both", "constant"),
    ("both", "pooled"),
    ("address", "both"),
    ("address", "original"),
    ("pooled", "original"),
    ("constant", "original"),
)
BINARY = (
    "verified",
    "t2",
    "strict",
    "complete",
    "exact_verified",
    "joint",
    "self_joint",
    "self_verified",
    "free_pass",
    "stable_verified",
    "full_rule",
)
METRICS = (*BINARY, "free_over", "gather_correct", "iou_ppm", "f1_ppm")


def tags(g, b):
    group = ["all", g["support"], g["gathers"]]
    if "skip" not in b:
        group.append("free_complete")
        if b["closed"]["status"] == "conflict":
            group.append("conflict")
            group.extend(sorted({x["rule"] for x in b["closed"]["issues"]}))
    return group


def raw(ev):
    return {**{k: ev[k] for k in KEYS}, **dict.fromkeys(EXTRA, 0)}


def parse(d):
    p, _, err = parse_output(compact(d["geometry"]), "geometry")
    if err:
        raise ValueError("Invalid drawing")
    return p


def assess(job):
    i, stamp, g, ref, d, b, shift = job
    out = {"rank": i, "source": stamp, "tags": tags(g, b), "proof": {}}
    old = g["scores"]["learned"]
    if not d:
        if not old["generation_rejected"]:
            raise ValueError("Dropped generation")
        return dict(**out, scores=dict.fromkeys(METHODS, raw(old)))
    truth = reference(ref)
    labels = expected(*truth)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    drafts = d["drawings"]
    base = drafts["original"]
    anchor = parse(base)
    free = g["proof"]["free"]["initial"]["ops"]
    forced = g["scores"]["fixed"]["complete"]
    original = d["policies"]["original"][1]
    owner = d["route"]["original"]
    if (
        owner != ["original", "original"]
        or d["design"] != scalar(ref)
        or d["shifted"] != shift
    ):
        raise ValueError("Unexpected reference hint")
    assignments = {}
    values = {}
    cache = {}
    for name, draft in drafts.items():
        paths = [m for m in d["solutions"] if d["route"][m][0] == name]
        if not 1 <= len(paths) <= len(RULES):
            raise ValueError("Projection coverage")
        ok = draft["status"] == "ok"
        p = parse(draft) if ok else None
        movement = round(displacement(anchor, p) * 1000) if ok else 0
        entry = {
            "drawing": draft,
            "solutions": {
                k: d["solutions"][paths[j % len(paths)]] for j, k in enumerate(RULES)
            },
        }
        v, tr = evaluate(ref, target, truth, entry, g["signed"])
        assignments[name] = tr["initial"]
        out["proof"][name] = {"initial": tr["initial"], "final": {}}
        if name == "original":
            if v[RULES[0]] != old:
                raise ValueError("Primary score drift")
            prop = plans(
                base["geometry"]["stitches"],
                original,
                tr["initial"]["ops"],
                d["design"],
                shift,
            )
            if compact(prop) != compact(d["policies"]):
                raise ValueError("Invalid intervention")
        for k, m in zip(RULES, paths):
            ev = v[k]
            out["proof"][name]["final"][m] = tr[k]
            step = d["solutions"][m]
            codes = d["policies"][m][1]
            z = raw(ev)
            if not ev["valid"]:
                cache[m] = z
                continue
            if not ok or step["status"] != "ok":
                raise ValueError("Projection unavailable")
            obj = draft["geometry"]
            q = restore(p, **step["step"])
            motion = displacement(p, q)
            if motion > 10.00001:
                raise ValueError("Budget exceeded")
            init = tr["initial"]
            ops = expand(obj, codes)
            agree = score(labels, obj["stitches"], ops, init["correspondence"])
            if (
                agree["all"]["complete"] != ev["complete"]
                or agree["all"]["match"] != ev["matched"]
                or sum(residual(q, t) > 3 for t in init["ops"]) != ev["over"]
            ):
                raise ValueError("Different evaluation map")
            issues = sum(int(residual(q, t) > 3) for t in free)
            own = int(bool(ops) and all(residual(q, t) <= 3 for t in ops))
            same = int(
                init["correspondence"] == assignments["original"]["correspondence"]
            )
            joint = ev["verified"] * agree["all"]["full_rule"]
            z.update(
                full_rule=agree["all"]["full_rule"],
                correct=agree["all"]["three"],
                gather_correct=agree["gather"]["three"],
                gather_side=agree["gather"]["side"],
                joint=joint,
                self=own,
                self_joint=own * joint,
                self_verified=own * ev["verified"],
                map_changed=1 - same,
                stable_verified=same * ev["verified"],
                free_complete=forced,
                free_matched=len(free),
                free_over=issues,
                free_pass=int(forced and not issues),
                closure_um=movement,
                moved=int(movement > 0),
                solve_um=round(motion * 1000),
                changed=int(m != "original"),
            )
            cache[m] = z
    for m in METHODS:
        owner, path = d["route"][m]
        if (
            d["policies"][owner][0] != d["policies"][m][0]
            or d["policies"][path][1] != d["policies"][m][1]
            or d["route"][path][0] != owner
        ):
            raise ValueError("Alias mismatch")
        values[m] = cache[path]
    return dict(**out, scores=values)


def report(rows):
    scores = []
    pairs = []
    for tag in sorted({x for r in rows for x in r["tags"]}):
        seq = [r["scores"] for r in rows if tag in r["tags"]]
        n = len(seq)
        for m in METHODS:
            sums = {k: sum(r[m][k] for r in seq) for k in (*KEYS, *EXTRA)}
            for k in ("iou_ppm", "f1_ppm", "closure_um", "solve_um"):
                sums[k] = round(sums[k] / n)
            scores.append(dict(support=tag, method=m, n=n, **sums))
        for a, b in PAIRS:
            fields = (
                METRICS
                if tag in ("all", "other")
                else ("verified", "free_pass", "self_joint")
            )
            delta = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("ppm") else 1)
                        for k in fields
                    ]
                    for r in seq
                ]
            )
            for k, v, ci in zip(fields, delta.T, interval(delta), strict=True):
                z = effect(tag, a, b, k, v, ci)
                if k not in BINARY:
                    z["p_ppm"] = ""
                pairs.append(z)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, draw, grade, pin, proposed, out, first):
    part = "first" if first else "all"
    pm, pf = inputs(proposed, part, "draw_design_scalar")
    _, df = inputs(draw, "all", "draw_role_amount")
    gm, gf = inputs(grade, "all", "grade_role_amount")
    bm, bf = inputs(pin, "all", "pin_endpoint_requests")
    hashes = [digest(p / "all/done.json") for p in (draw, grade, pin)]
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and pm["paired"] == digest(paired / "paired.json")
        and pm["refs"] == gm["refs"] == digest(refs)
        and pm["sources"] == bm["sources"][:2] == hashes[:2]
        and gm["source"] == hashes[0]
    ):
        raise ValueError("Incompatible inputs")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes + [digest(proposed / "protocol.json")],
            "helpers": signature(
                (
                    *gm["helpers"],
                    "draw_design_scalar",
                    "grade_port_stream",
                    "free_boundary_lengths",
                    "score_rule_recovery",
                    "score_joint_runs",
                    "score_stitch_program",
                    "score_coupled_images",
                    "intervene_matched_ratios",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    cases = cohort(paired, refs)[112:]
    prev = None if first else inputs(out, "first", "grade_design_scalar")[1]
    rows = []
    output = {}

    def jobs():
        for j, ref in enumerate(cases[: 8 if first else 388]):
            i = 113 + j
            name = f"case_{i:03d}.json"
            if prev and i <= 120:
                row = checked(out, prev, i)
                if row["input"] != pf[name]:
                    raise ValueError("Changed pilot")
                rows.append(row)
                output[name] = prev[name]
                continue
            if not first and (out / name).exists():
                row = checked(out, {name: digest(out / name)}, i)
                if row["input"] != pf[name]:
                    raise ValueError("Different predictions")
                rows.append(row)
                output[name] = digest(out / name)
                continue
            g = checked(grade, gf, i)
            b = checked(pin, bf, i)["result"]
            p = checked(proposed, pf, i)
            if g["design"] != ref["design_id"] or p["input"] != [df[name], gf[name]]:
                raise ValueError("Wrong pairing")
            yield i, stamp, g, ref, p["result"], b, scalar(cases[(j + 194) % 388])

    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as pool:
        for item in pool.map(assess, jobs()):
            i = item["rank"]
            name = f"case_{i:03d}.json"
            item["input"] = pf[name]
            record_json(out / name, json.loads(compact(item)))
            output[name] = digest(out / name)
            rows.append(item)
            if i % 10 == 0:
                print(i, flush=True)
    rows.sort(key=lambda x: x["rank"])
    if [x["rank"] for x in rows] != list(range(113, 121 if first else 501)):
        raise ValueError("Incomplete archive")
    finish(out, part, output, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "pin", "proposed", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
