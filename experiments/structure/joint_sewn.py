"""Follow fixed sewn-slot decisions into Joint Free drawings and their rematches."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from anonymous_pattern import name, plan
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_role_pool import project
from grade_neutral_joint import EXTRA, FIELDS, geometry, program
from grade_stitch_vertex import as_trace
from grade_typed_links import SUPPORT
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from rank_seam_probability import PLANS
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure

from experiments.structure import evaluate_walk as base
from experiments.structure.draw_sewn import GROUPS, QUALITY
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/sewn-address-joint.md")
ARCHIVES = {
    "plans": (
        "plan_conditional_links",
        "ba255856330d6335df1b80054a2685f8ede2519a518cbff4db827e2049031ec1",
    ),
    "draw": (
        "draw_conditional_links",
        "0bfd4c055dd0b96767e0ef55c47d1f7da05cc49308e5b438d8636701eb9ae70d",
    ),
    "neutral_joint": (
        "project_neutral_joint",
        "352c7da2555545694c7e709fe46e6d526c96aa1b335c83edd208e315af7bc3a9",
    ),
    "edge_budget_plans": ("rank_edge_budgets", PLANS),
    "slot_development/predict": (
        None,
        "657a88f4864d2ada6908a540d7b1cc30143890209e8ba9294add98042a9d476e",
    ),
}
GRADING = {
    "slot_development/grade": (None, GROUPS),
    "neutral_grade": (
        "grade_neutral_joint",
        "fbeb24bae490f994e3ec6ab287d34b755c33c029a0e3d5bde28d6d72d31ecc01",
    ),
}
BASELINES = ("raw", "equal", "separate", "declared")
METHODS = ("named", "ordinal")


def archives(root, which):
    files = {}
    for k, (script, h) in which.items():
        folder = root / k
        if digest(folder / "all/done.json") != h:
            raise ValueError("Unknown archive " + k)
        if script:
            files[k] = inputs(folder, "all", script)[1]
        else:
            base.check(folder, "all")
            files[k] = read(folder / "all/done.json")["files"]
    return files


def transfer(q, obj):
    g = q["graph"]
    sizes = {p["name"]: len(p["edges"]) for p in g["panels"]}
    ren = {p: name(i) for i, p in enumerate(sorted(sizes))}
    if {ren[p]: n for p, n in sizes.items()} != structure(obj)[0]:
        raise ValueError("Panel dimensions changed")

    def link(a, b, f):
        return ((ren[a[0]], a[1]), (ren[b[0]], b[1]), f)

    index = {link(*v): i for i, v in enumerate(g["stitches"])}
    order = [index.get((tuple(a), tuple(b), f)) for a, b, f in obj["stitches"]]
    if None in order or sorted(order) != list(range(len(g["stitches"]))):
        raise ValueError("Changed endpoints or flip")
    result = {}
    for m in METHODS:
        codes = q["votes"][m]["ops"]
        if len(codes) != len(order):
            raise ValueError("Missing instruction")
        result[m] = [codes[j] for j in order]
    return result


def execute(src):
    choice = src["slot_development/predict"]["proposals"][0]
    cand = src["edge_budget_plans"]["candidates"][0]
    seq = cand["actions"]
    if (
        seq != src["plans"]["plans"]["joint"]["actions"]
        or choice["graph"]["stitches"] != cand["links"]
        or choice["votes"]["named"]["ops"] != cand["codes"]["procedure"]
    ):
        raise ValueError("Changed proposal")
    d = draft(src)
    if d["status"] != "ok":
        return {"rejection": d["status"]}
    if plan(seq)[1] != d["geometry"]["stitches"]:
        raise ValueError("Stitch stream changed")
    return project(d, transfer(choice, d["geometry"]), src["neutral_joint"])


def draft(src):
    b = src["draw"]
    return b["drawings"][b["owners"]["joint"]]["free"]["drawing"]


def evaluate(d, record, neutral, old, ref, pilot):
    scores = {m: old["scores"][m] for m in BASELINES}
    if d["status"] != "ok":
        if (
            record.get("rejection") != d["status"]
            or not scores["raw"]["generation_rejected"]
        ):
            raise ValueError("Lost rejection")
        for m in METHODS:
            scores[m] = scores["raw"]
        return scores, {}
    obj = d["geometry"]
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    target = reference(ref)
    labels = expected(*target)
    start, tr, p = initial(d, *target, None)
    if compact(tr) != compact(old["proof"]["initial"]):
        raise ValueError("Changed initial map")
    trace = as_trace(tr)
    ctx = mapping_of(p, ref, trace)
    issues = failures(p)
    known = {}
    proofs = {}
    for m in ("equal", *METHODS) if pilot else METHODS:
        r = neutral if m == "equal" else record
        ops = expand(obj, r["rules"][m])
        sol = r["solutions"][m]
        key = compact(sol)
        if key not in known:
            known[key] = geometry(p, ctx, trace, start, issues, sol, exact)
        z, q, proofs[m] = known[key]
        out = program(q, z, ops, labels, obj["stitches"], trace, exact)
        if m == "equal" and out != scores[m]:
            raise ValueError("Equality replay failed")
        scores[m] = out
    return scores, proofs


def cases(root, paired, refs, pred, ids):
    files = archives(root, ARCHIVES)
    if pred:
        files.update(archives(root, GRADING))
        truth = cohort(paired, refs)
        index = read(pred / "all/done.json")["files"]
    for i in ids:
        sig = {k: f[f"case_{i:03d}.json"] for k, f in files.items()}
        src = {k: checked(root / k, f, i) for k, f in files.items()}
        if (
            src["slot_development/predict"]["plan"] != sig["edge_budget_plans"]
            or src["draw"]["input"] != sig["plans"]
            or any(
                src["neutral_joint"]["input"][k] != sig[k] for k in ("plans", "draw")
            )
        ):
            raise ValueError("Unpaired drawings")
        if not pred:
            yield {"rank": i, "input": sig, "projection": execute(src)}
            continue
        rec = checked(pred, index, i)
        old = src["neutral_grade"]
        if rec["input"] != {k: sig[k] for k in ARCHIVES} or any(
            old["input"][k] != sig[k] for k in ("neutral_joint", "draw")
        ):
            raise ValueError("Unpaired grades")
        scores, proof = evaluate(
            draft(src),
            rec["projection"],
            src["neutral_joint"],
            old,
            truth[i - 1],
            i in PILOT,
        )
        info = src["slot_development/grade"]
        yield {
            "rank": i,
            "input": sig,
            "scores": scores,
            "proof": proof,
            "structural": info["scores"]["first"],
            **{k: info[k] for k in ("group", "unseen", "novel")},
        }


def stage(r):
    a, b = [int(r["structural"][m] == 4) for m in METHODS]
    return ("gain" if b else "loss") if a != b else ("both" if a else "neither")


def passes(diff, n):
    return (
        diff["joint"] >= 3
        and diff["verified"] >= 0
        and diff["t1_fail"] <= 0
        and min(diff[k] for k in QUALITY) >= -1000 * n
    )


def tables(records):
    totals = []
    changes = []
    transitions = []
    gate = []
    measures = (
        "joint",
        "verified",
        "full_rule",
        "t2",
        "t1_fail",
        "fixed",
        "harmed",
        *QUALITY,
        "cd_um",
    )
    for tag, n in SUPPORT.items():
        sub = [r for r in records if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Support drift")
        for m in (*BASELINES, *METHODS):
            g = [r["scores"][m] for r in sub]
            t = {k: sum(x[k] for x in g) for k in (*FIELDS, *EXTRA)}
            t["no_match"] = sum(int(x["valid"] and not x["matched"]) for x in g)
            t["peak_um"] = max(x["peak_um"] for x in g)
            for k in (*QUALITY, "cd_um"):
                t[k] = round(t[k] / n)
            totals.append({"support": tag, "method": m, "n": n, **t})
        diff = np.array(
            [
                [r["scores"]["ordinal"][k] - r["scores"]["named"][k] for k in measures]
                for r in sub
            ]
        )
        if tag == "all":
            gate.append(
                {
                    "advance": int(
                        passes(dict(zip(measures, diff.sum(0), strict=True)), n)
                    )
                }
            )
        scale = np.array(
            [1e-6 if k in QUALITY else 0.001 if k == "cd_um" else 1.0 for k in measures]
        )
        bounds = cluster([r["group"] for r in sub], diff * scale)
        for k, col, b in zip(measures, diff.T, bounds, strict=True):
            changes.append(
                {
                    "support": tag,
                    "metric": k,
                    "higher": int(sum(col > 0)),
                    "lower": int(sum(col < 0)),
                    **{j: b[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    groups = Counter(stage(r) for r in records)
    if groups != Counter(gain=11, loss=1, both=99, neither=389):
        raise ValueError("Structural changes drifted")
    for key, n in groups.items():
        sub = [r["scores"] for r in records if stage(r) == key]
        for k in ("complete", "full_rule", "self_pass", "verified", "joint"):
            a, b = np.array([[s[m][k] for m in METHODS] for s in sub]).T
            transitions.append(
                {
                    "structural": key,
                    "n": n,
                    "metric": k,
                    "named": int(a.sum()),
                    "ordinal": int(b.sum()),
                    "gain": int(sum(b > a)),
                    "loss": int(sum(b < a)),
                }
            )
    return {
        "slotjoint_counts.csv": totals,
        "slotjoint_pairs.csv": changes,
        "slotjoint_trace.csv": transitions,
        "slotjoint_gate.csv": gate,
    }


def run(root, paired, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "slot_joint"
    out = study / stage
    out.mkdir(parents=True, exist_ok=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": {k: h for k, (_, h) in ARCHIVES.items()},
        "helpers": signature(
            (
                "draw_role_pool",
                "run_free_boundary",
                "grade_neutral_joint",
                "anonymous_pattern",
                "score_rule_recovery",
                "predict_receiver",
                "score_stitch_vertex",
                "cluster_plan_rules",
                "score_coupled_images",
                "grade_stitch_vertex",
                "guard_cut_geometry",
                "score_stitch_program",
                "stitch_topology",
            )
        ),
        "paired": digest(paired / "paired.json"),
        "engine": digest(Path("sewable/gen/stitch_program.py")),
    }
    pred = None
    if stage == "grade":
        pred = study / "execute"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Invalid predictions")
        stamp.update(
            pred=digest(pred / "all/done.json"),
            refs=digest(refs),
            grade={k: h for k, (_, h) in GRADING.items()},
        )
    stream = cases(root, paired, refs, pred, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream, strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 100 == 0:
            print(stage, j, flush=True)
        if published or not first and j in PILOT:
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        if stage == "grade":
            rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("execute", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
