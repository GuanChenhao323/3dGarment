"""Separate geometric, placement and naming cues in the 8B panel assignment."""

import argparse
import json
from pathlib import Path

import numpy as np
import paired_fidelity as fidelity
import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from match_witness import EPS, assign
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from experiments.structure import evaluate_walk as base
from experiments.structure import sewn_mapping as engine
from experiments.structure import signed_panels as alg
from sewable.eval.metrics import match_edges
from sewable.gen.stitch_program import compact

CONTACTS = "d3c1413181e1e462a2699809d404b7345f58c30b3c5f20a251c846da3eaaa735"
SPEC = Path("docs/panel-pose.md")
STUDY = "panel_pose"
ARMS = ("geometry", "program")
METHODS = ("shape", "center", "normal", "pose", "shift", "name")


def witness(a, b, left, right, x, y, cost, original):
    shape = {
        (p.name, q.name): float(cost[i, j])
        for i, p in enumerate(left)
        for j, q in enumerate(right)
    }
    best, edges = alg.minimum(a, b, shape)
    delta = sum(shape[k, best[k]] - shape[k, original[k]] for k in best)
    if delta < -EPS:
        raise ValueError("Invalid lower bound")
    idx = {v.name: i for i, v in enumerate(right)}
    changed = []
    for i, p in enumerate(left):
        k = p.name
        old, new = original[k], best[k]
        if old == new:
            continue
        j, t = idx[old], idx[new]
        v = right[j].samples
        z = right[t].samples
        dist = engine.chamfer_2d(v, z)
        reflected = engine.chamfer_2d(v * [-1, 1], z)
        before = np.linalg.norm(x[i] - y[j], axis=1)
        after = np.linalg.norm(x[i] - y[t], axis=1)
        changed.append(
            {
                "identical": int(dist <= EPS),
                "reflected": int(reflected + EPS < dist),
                "name": int(new == k),
                "old_name": int(old == k),
                "center": int(after[0] + EPS < before[0]),
                "normal": int(after[1] + EPS < before[1]),
                "opposite": int(y[j, 1] @ y[t, 1] < -0.9),
                "closer": int(shape[k, new] + EPS < shape[k, old]),
                "from": old,
                "to": new,
                "key": k,
                "before": before.tolist(),
                "after": after.tolist(),
            }
        )
    if len(changed) < 2:
        raise ValueError("Expected a nonidentity permutation")
    return {
        "delta": delta,
        "moved": changed,
        "best": best,
        "edges": sorted(edges.items()),
    }


def analyze(text, arm, gt, row):
    blocked = row["reason"] == "panel"
    result = {
        "oriented": row["oriented"],
        "blocked": int(blocked),
        "original": row["results"]["original"]["complete"],
        "proof": None,
        "methods": {},
    }
    if not row["oriented"]:
        if result["original"] or blocked:
            raise ValueError("Invalid exclusion")
        return result
    p = parse_output(text, arm)[0]
    a, b = engine.system(p), engine.system(gt)
    left, right = [engine._geoms(z, 2.0, "centroid") for z in (p, gt)]
    x, y = alg.descriptors(p, left), alg.descriptors(gt, right)
    costs = alg.costs(left, right, x, y)
    cache = {}
    for name, d in costs.items():
        panels = {left[i].name: right[j].name for i, j in assign(d)}
        feasible = alg.feasible(a, b, panels)
        signed = False
        if feasible:
            mapping = {}
            for u, v in panels.items():
                if (u, v) not in cache:
                    cache[u, v] = match_edges(p.panels[u], gt.panels[v])
                for _, j in a[0][u]:
                    if j in cache[u, v]:
                        mapping[u, j] = v, cache[u, v][j]
            signed = engine.signed(a, b, panels, mapping)
        result["methods"][name] = {
            "feasible": int(feasible),
            "signed": int(signed),
            "panels": panels,
        }
        if name == "shape":
            if (
                panels != row["panels"]
                or feasible == blocked
                or signed != result["original"]
            ):
                raise ValueError("Changed original")
            if blocked:
                result["proof"] = witness(a, b, left, right, x, y, d, panels)
    return result


def tables(rows):
    changes = []
    proofs = []
    for k in ARMS:
        for tag in ("all", "unseen", "oriented", "blocked", "original"):
            seq = [
                r[k]
                for r in rows
                if tag == "all" or (r["unseen"] if tag == "unseen" else r[k][tag])
            ]
            for m in METHODS:
                pairs = [
                    (v["methods"].get(m, {}), v["methods"].get("shape", {}))
                    for v in seq
                ]
                z = {"drawing": k, "subset": tag, "method": m, "n": len(seq)}
                for f in ("feasible", "signed"):
                    z[f] = sum(t.get(f, 0) for t, b in pairs)
                    z[f + "_gain"] = sum(t.get(f, 0) > b.get(f, 0) for t, b in pairs)
                    z[f + "_loss"] = sum(t.get(f, 0) < b.get(f, 0) for t, b in pairs)
                changes.append(z)
        ps = [r[k]["proof"] for r in rows if r[k]["blocked"]]
        moved = [v for q in ps for v in q["moved"]]
        proofs.append(
            {
                "drawing": k,
                "blocked": len(ps),
                "tie": sum(q["delta"] <= EPS for q in ps),
                "within_two": sum(q["delta"] <= 2 + EPS for q in ps),
                "swap": sum(len(q["moved"]) == 2 for q in ps),
                "changed": len(moved),
                **{
                    f: sum(v[f] for v in moved)
                    for f in (
                        "identical",
                        "reflected",
                        "name",
                        "old_name",
                        "center",
                        "normal",
                        "opposite",
                        "closer",
                    )
                },
            }
        )
    return {"panel_pose.csv": changes, "panel_pose_witness.csv": proofs}


def validate(reports):
    for k, blocked, count in (("geometry", 34, 141), ("program", 40, 126)):
        totals = {
            v["subset"]: v
            for v in reports["panel_pose.csv"]
            if v["drawing"] == k and v["method"] == "shape"
        }
        if (totals["blocked"]["n"], totals["all"]["signed"], totals["unseen"]["n"]) != (
            blocked,
            count,
            111,
        ):
            raise ValueError("Wrong population")


def run(root, continuation, paired, refs, validation, published):
    torch.set_num_threads(1)
    private(root)
    source = root / "free_competition"
    out = root / STUDY
    out.mkdir(exist_ok=True)
    m = locked(source / "all/done.json", CONTACTS)
    meta, idx = fidelity.join(continuation)
    if (
        digest(source / "protocol.json") != m["source"]
        or digest(continuation / "all.json") != fidelity.SEALS[2]
        or digest(validation / "graded.json") != fidelity.SEALS[0]
        or meta["base"] != digest(validation / "grade/protocol.json")
        or read(validation / "grade/protocol.json")["reference"] != digest(refs)
    ):
        raise ValueError("Wrong parent")
    cases, texts, seal = answers(paired, validation, False)
    targets = cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": CONTACTS,
        "validation": seal,
        "reference": digest(refs),
        "helpers": signature(
            (
                "match_witness",
                "stitch_topology",
                "project_stitch_addresses",
                "score_stitch_program",
            )
        ),
        "engine": digest(Path(engine.__file__)),
        "alg": digest(Path(alg.__file__)),
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")

    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            labels = checked(source, m["files"], i)
            ref = targets[i - 1]
            c = read(continuation / f.name)
            if (
                digest(continuation / f.name) != idx[f.name]
                or c["rank"] != i
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("images", "design_id", "garment_id")
                )
            ):
                raise ValueError("Wrong input")
            gt = reference(ref)[0] if any(labels[k]["oriented"] for k in ARMS) else None
            data = {k: analyze(texts[k][i - 1], k, gt, labels[k]) for k in ARMS}
            obj = json.loads(
                compact(
                    {
                        **data,
                        "rank": i,
                        "unseen": c["unseen"],
                        "source": digest(out / "protocol.json"),
                        "input": m["files"][f.name],
                    }
                )
            )
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different correspondence")
            rows.append(obj)
            files[f.name] = digest(f)
            if i % 50 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if reports:
            validate(reports)
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "continuation", "paired", "refs", "validation"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
