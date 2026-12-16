"""Score common-start allowance projections and compare them to frozen attachment."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_joint_ease import SOURCES as FROZEN
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_port_stream import RULES, evaluate
from grade_simultaneous import FIELDS, self_check
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from project_joint_ease import POLICIES
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

SOURCES = {
    **FROZEN,
    "project_ease": "project_joint_ease",
    "audit_ease": "audit_joint_ease",
}
ARMS = (*POLICIES, "attached")
METRICS = (
    "verified",
    "joint",
    "exact_joint",
    "self_pass",
    "t1_fail",
    "over",
    "fixed",
    "harmed",
    "t2",
    "strict",
    "iou_ppm",
    "f1_ppm",
)
CONTROLS = ("separate", "attached", "ease_count", "lookup", "categorical")


def measure(d, sig, ref, pilot):
    p = d["project_ease"]
    a = d["audit_ease"]
    g = d["garments"]
    draw = d["draw"]
    j = d["joint_ease"]
    if not (
        p["input"] == [sig["joint_ease"], sig["draw"]]
        and all(a["input"][k] == sig[k] for k in FROZEN)
        and a["tags"] == g["tags"]
    ):
        raise ValueError("Unpaired projection")
    owner = draw["owners"]["joint"]
    block = draw["drawings"][owner]
    base = block["entries"]["separate"]
    initial = g["proof"][owner]["initial"]
    baseline = g["scores"]["joint"]
    exact = d["intent_links"]["results"]["joint"]["exact"]
    sol = p["solutions"]
    if sol["separate"] != base["solution"]:
        raise ValueError("Separate changed")
    # Share geometry scores only for byte-equivalent solutions on this same draft.
    cache = {compact(sol["separate"]): baseline}
    needed = {compact(v): v for v in sol.values()}
    if not pilot:
        needed.pop(compact(sol["separate"]))
    proof = {}
    keys = list(needed)
    if keys:
        truth = reference(ref)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        for offset in range(0, len(keys), len(RULES)):
            part = keys[offset : offset + len(RULES)]
            batch = {k: needed[part[i % len(part)]] for i, k in enumerate(RULES)}
            scores, tr = evaluate(
                ref,
                target,
                truth,
                {"drawing": base["drawing"], "solutions": batch},
                exact,
            )
            if json.loads(compact(tr["initial"])) != initial:
                raise ValueError("Initial matches changed")
            for m, key in zip(RULES, part, strict=False):
                data = {k: scores[m][k] for k in FIELDS}
                if key in cache and any(cache[key][k] != v for k, v in data.items()):
                    raise ValueError("Pilot baseline drift")
                cache[key] = data
                proof[next(k for k in POLICIES if compact(sol[k]) == key)] = tr[m]
    result = {}
    for arm in ARMS:
        k = "interval" if arm == "attached" else arm
        v = sol["separate" if arm == "attached" else arm]
        frozen = a["scores"][k]
        changed = int(v != sol["separate"])
        data = {t: cache[compact(v)][t] for t in FIELDS}
        own = frozen["self_pass"]
        if changed or pilot:
            item = {
                "drawing": base["drawing"],
                "solution": v,
                "rules": j["policies"][k],
            }
            own = self_check(item, block["free"], None)["self_pass"]
            if not changed and own != frozen["self_pass"]:
                raise ValueError("Different fixed compliance")
        joint = data["verified"] * own * frozen["full_rule"]
        if not changed and joint != frozen["joint"]:
            raise ValueError("Changed attachment")
        result[arm] = {
            **data,
            "self_pass": own,
            "full_rule": frozen["full_rule"],
            "joint": joint,
            "exact_joint": joint * exact,
            "solution_changed": changed,
        }
    return result, proof


def tables(rows):
    scores = []
    pairs = []
    for tag, n in STRATA.items():
        group = [r["scores"] for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Denominator changed")
        if not group:
            continue
        for k in ARMS:
            total = {f: sum(r[k][f] for r in group) for f in group[0][k]}
            for f in ("iou_ppm", "f1_ppm"):
                total[f] = round(total[f] / len(group))
            scores.append(dict(support=tag, method=k, n=len(group), **total))
        for b in CONTROLS:
            z = np.array([[r["interval"][f] - r[b][f] for f in METRICS] for r in group])
            scale = np.array([1 if k.endswith("_ppm") else 1000000 for k in METRICS])
            ci = interval(z * scale / 1e6)
            for f, col, (avg, lo, hi) in zip(METRICS, z.T, ci, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "n": len(group),
                        "method": "interval",
                        "control": b,
                        "metric": f,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        "same": int(sum(col == 0)),
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "grade_ease"
    script = Path(__file__).stem
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    a = src["audit_ease"][0]
    p = src["project_ease"][0]
    ids = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if not (
        a["refs"] == digest(refs)
        and a["paired"] == digest(paired / "paired.json")
        and p["plan"] == digest(Path("docs/joint-ease-execution.md"))
        and all(v == ids[k] for m in (a["sources"], p["inputs"]) for k, v in m.items())
    ):
        raise ValueError("Changed experiment")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **p["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_port_stream",
                    "grade_simultaneous",
                    "summarize_visual_mates",
                )
            ),
        },
        "sources": ids,
        "refs": a["refs"],
        "paired": a["paired"],
    }
    if published:
        m, files = inputs(out, "all", script)
        if m != meta:
            raise ValueError("Stale projection")
        rows = [checked(out, files, i) for i in range(1, 501)]
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != Path("reports/execute_ease_" + k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("verified 500 outcomes and both projection tables")
        return
    truth = cohort(paired, refs)
    old = None if first else inputs(out, "first", script)[1]
    rows = []
    saved = {}
    if not first:
        record_json(out / "protocol.json", meta)
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        d = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
        scores, proof = measure(d, sig, truth[i - 1], i in PILOT)
        row = {
            "rank": i,
            "input": sig,
            "tags": d["garments"]["tags"],
            "scores": scores,
            "proof": proof,
        }
        rows.append(row)
        if not first:
            row["source"] = digest(out / "protocol.json")
            row = json.loads(compact(row))
            if i in PILOT and checked(out, old, i) != row:
                raise ValueError("Pilot changed")
            record_json(out / name, row)
            saved[name] = digest(out / name)
        if i % 25 == 0:
            print("graded", i, flush=True)
    data = tables(rows)
    if first:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        for row in rows:
            name = f"case_{row['rank']:03d}.json"
            row["source"] = digest(out / "protocol.json")
            record_json(out / name, row)
            saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, data)
    print(render(data["scores.csv"][:6]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
