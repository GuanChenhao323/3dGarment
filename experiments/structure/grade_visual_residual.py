"""Grade sealed residual edits, then audit the pool and true graph with answers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from audit_stitch_novelty import records
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_exchange as ex
from experiments.structure import evaluate_recurring as historic
from experiments.structure import visual_residual as model
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

METHODS = model.METHODS
METRICS = ("both", "incidence", "oriented", "exact", "kind", "direction", "full")
SCORES = ("raw", "white", "joint")


def poolcheck(j, ws, p, grade, ref, geom):
    dec = ws["dec"]
    v = p["plans"]["typed"]
    start = dec.offsets[:-1] + v["picks"]
    changes, a, b, scores, _, choices, weights = model.menu(
        v,
        dec,
        ws["ports"],
        ws["y"][ws["neighbors"][j]],
        ws["merged"][j],
        ws["spaces"],
        j,
    )
    if (
        p["size"] != len(a)
        or p["indices"] != model.fit.checksum(np.stack([a, b]))
        or p["components"] != json.loads(compact(changes))
        or p["scores"]
        != model.fit.checksum(
            np.stack([scores[k] for k in ("raw", "white", "joint", "shift")])
        )
        or choices != {k: r["index"] for k, r in p["details"].items()}
    ):
        raise ValueError("Candidate drift")
    target = structure(json.loads(ref["geometry_text"]))
    truth = rings(annotated(target, truth=expected(*reference(ref))), True)
    if geom["garment_id"] != ref["garment_id"]:
        raise ValueError("ID drift")
    codes = np.array(ex.broad(dec, json.loads(target_of(geom))))
    delta = {
        k: model.compare(space, dec.codes[start], codes, j)
        for k, space in zip(("raw", "white"), ws["spaces"], strict=True)
    }
    counts = np.stack((dec.classes * dec.is_panel, dec.classes * ~dec.is_panel))
    totals = counts[:, start].sum(1)
    shifts = np.zeros((len(changes), 2), int)
    for i, c in enumerate(changes[1:], 1):
        g, h = np.array(c).T
        shifts[i] = (counts[:, h] - counts[:, start[g]]).sum(1)
    ok = (totals + shifts[a] + shifts[b] == np.array(list(map(len, target)))).all(1)
    hits = np.zeros((len(a), len(METRICS)), bool)
    hits[:, 0] = ok
    for t in np.flatnonzero(ok):
        ids = model.edit(start, changes, a[t], b[t])
        q = attach(dec, dec.unpack(ids, *weights), ws["bank"], ws["z"][j])
        data = named(q)
        z = compare(data, target)
        if not z["both"]:
            raise ValueError("Wrong counts")
        level = (
            match(rings(annotated(data, ops=q["operations"]), True), truth)
            if z["oriented"]
            else 0
        )
        if (level > 0) != bool(z["oriented"]):
            raise ValueError("Different order")
        hits[t, 1:] = [
            z["incidence"],
            z["oriented"],
            z["exact"],
            level >= 2,
            level >= 3,
            level >= 4,
        ]
    for m, t in choices.items():
        if list(map(int, hits[t])) != [grade["scores"][m][k] for k in METRICS]:
            raise ValueError("Selected plan outside pool")
    levels = {}
    for subset, mask in (("one", a == 0), ("two", a >= 0)):
        levels[subset] = {
            k: int(v) for k, v in zip(METRICS, hits[mask].any(0), strict=True)
        }
    graph = hits[:, 1]
    best = {}
    for k in SCORES:
        v = scores[k]
        yes = int(np.argmin(np.where(graph, v, np.inf))) if graph.any() else None
        no = int(np.argmin(np.where(~graph, v, np.inf))) if not graph.all() else None
        best[k] = {
            "correct": yes,
            "incorrect": no,
            "gap": float(v[yes] - v[no])
            if yes is not None and no is not None
            else None,
        }
    return {
        "levels": levels,
        "best": best,
        "reference_delta": delta,
        "details": p["details"],
        "size": len(a),
        "singles": p["singles"],
    }


def tables(rows):
    counts = []
    coverage = []
    paired = []
    tests = []
    totals = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing cohort")
        x = {}
        for m in METHODS:
            cols = [r["scores"][m] for r in sub]
            x[m] = np.array([[v[k] for k in METRICS] for v in cols])
            t = {
                "support": tag,
                "method": m,
                "n": n,
                **{k: sum(v[k] for v in cols) for k in sorted(cols[0])},
                "changed": sum(r["details"][m]["pieces"] > 0 for r in sub),
                "double": sum(r["details"][m]["pieces"] == 2 for r in sub),
            }
            counts.append(t)
            totals[tag, m] = t
        for m in METHODS:
            if m == "joint":
                continue
            dif = x["joint"] - x[m]
            for k, v, ci in zip(
                METRICS, dif.T, cluster([r["group"] for r in sub], dif), strict=True
            ):
                paired.append(
                    {
                        "support": tag,
                        "baseline": m,
                        "metric": k,
                        "gain": int((v > 0).sum()),
                        "loss": int((v < 0).sum()),
                        **{
                            h: ci[h]
                            for h in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
        for pool, field in (("one", "singles"), ("two", "size")):
            coverage.append(
                {
                    "support": tag,
                    "pool": pool,
                    "n": n,
                    "plans": sum(r[field] for r in sub),
                    **{k: sum(r["levels"][pool][k] for r in sub) for k in METRICS},
                }
            )
        for k in SCORES:
            for name, g in (
                ("all", sub),
                ("miss", [r for r in sub if not r["scores"]["typed"]["incidence"]]),
            ):
                available = [r for r in g if r["levels"]["two"]["incidence"]]
                gaps = [
                    r["best"][k]["gap"]
                    for r in available
                    if r["best"][k]["gap"] is not None
                ]
                tests.append(
                    {
                        "support": tag,
                        "source": name,
                        "score": k,
                        "n": len(g),
                        "absent": len(g) - len(available),
                        "all_correct": len(available) - len(gaps),
                        "better": sum(u < -1e-7 for u in gaps),
                        "tied": sum(abs(u) <= 1e-7 for u in gaps),
                        "worse": sum(u > 1e-7 for u in gaps),
                        "reference_better": sum(
                            r["reference_delta"][k] < -1e-7 for r in g
                        )
                        if k != "joint"
                        else -1,
                    }
                )
    a = totals["novel", "joint"]
    b = totals["novel", "typed"]
    t = totals["all", "joint"]
    z = totals["all", "typed"]
    if [b["incidence"], b["oriented"], z["incidence"], z["full"]] != [5, 4, 308, 113]:
        raise ValueError("Original drift")
    repeat = (
        a["incidence"] >= b["incidence"] + 4
        and a["oriented"] >= b["oriented"] + 3
        and a["incidence"]
        > max(totals["novel", k]["incidence"] for k in ("single", "shift"))
        and t["incidence"] >= z["incidence"] - 5
        and t["full"] >= z["full"] - 2
    )
    f = next(
        v
        for v in tests
        if (v["support"], v["source"], v["score"]) == ("novel", "miss", "white")
    )
    return {
        "residual_counts.csv": counts,
        "residual_pairs.csv": paired,
        "residual_pools.csv": coverage,
        "residual_tests.csv": tests,
        "residual_gate.csv": [
            {
                "repeat": int(repeat),
                "metric_screen": int(2 * f["reference_better"] >= f["n"]),
            }
        ],
    }


def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = root / model.STUDY / "execute"
    ex.base.check(src, "all")
    expected_src = model.stamp(root, paired)
    if (
        read(src / "protocol.json") != expected_src
        or digest(src / "all/done.json")
        != "6fa54d9650711fd6b99dc2485d76a278571c8c671938cab7ccff59b74e04b3fb"
    ):
        raise ValueError("Different proposals")
    d = src.parent / "grade"
    part = "first" if first else "all"
    stamp = {
        "proposals": digest(src / "all/done.json"),
        "code": digest(Path(__file__)),
        "refs": digest(refs),
        "geometry": digest(paired / "geometry.val.jsonl"),
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "grade_typed_links",
                "grade_conditional_links",
                "cluster_plan_rules",
                "score_prefix_beam",
                "score_coupled_images",
                "score_stitch_program",
                "score_rule_recovery",
                "stitch_topology",
                "audit_sewn_order",
            )
        ),
    }
    ws = model.workspace(features, data, serial, plain, root, paired)
    truth = cohort(paired, refs)
    val = list(records(paired / "geometry.val.jsonl"))
    index = read(src / "all/done.json")["files"]
    if first:
        d.mkdir(exist_ok=True)
        record_json(d / "protocol.json", stamp)
    else:
        ex.base.check(d, "first")
        if read(d / "protocol.json") != stamp:
            raise ValueError("Pilot drift")
    if published:
        ex.base.check(d, part)
    rows = []
    saved = {}
    ids = PILOT if first else range(1, 501)
    for i, r in zip(ids, historic.grade(root, paired, refs, src, ids), strict=True):
        if r["rank"] != i:
            raise ValueError("Rank mismatch")
        f = f"case_{i:03d}.json"
        p = checked(src, index, i)
        scores = poolcheck(i - 1, ws, p, r, truth[i - 1], val[i - 1])
        obj = json.loads(
            compact({"source": digest(d / "protocol.json"), **r, **scores})
        )
        if published or not first and i in PILOT:
            if read(d / f) != obj:
                raise ValueError("Row drift")
        else:
            record_json(d / f, obj)
        saved[f] = digest(d / f)
        rows.append(obj)
        if len(rows) % 100 == 0:
            print("graded", len(rows), flush=True)
    extra = tables(rows) if not first else {}
    if not published:
        finish(d, part, saved, extra)
    for name, v in extra.items():
        f = d / part / name
        if (
            f.read_bytes() != render(v)
            or published
            and f.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Different table")
        print(name, digest(f))
    print(part, digest(d / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        group.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
