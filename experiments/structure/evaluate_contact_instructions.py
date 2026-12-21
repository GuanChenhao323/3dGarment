"""Compare image, shifted and frequency decisions under the same cyclic correspondence test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import contact_instructions as model
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

BLIND = "03eb765bddbc033e7728d99b790897ed90db6e5ac3bc5703a724a5de959c5a70"
ASSISTED = "06d9ebd97336a16e32e0d634088c5bb76e29c76b4818256bdfe6c800a94d956d"
METRICS = ("kind", "direction", "full", "common")


def score(v, r, old, order, exact):
    if "failure" in v:
        if v != r or old["valid"]:
            raise ValueError("Different rejection")
        return {
            m: dict.fromkeys(
                (
                    "valid",
                    "oriented",
                    "exact",
                    "pairs",
                    "fallback",
                    "changed",
                    "different",
                    *METRICS,
                ),
                0,
            )
            for m in model.METHODS
        }
    q = v["partners"]
    codes = r["codes"]
    if codes["original"] != q["operations"] or len(model.request(v)) != r["pairs"]:
        raise ValueError("Different input")
    different = int(codes["separate"] != codes["joint"])
    known = {}
    out = {}
    for m in model.METHODS:
        key = compact(codes[m])
        if key not in known:
            a = annotated(named(q), ops=codes[m])
            u = match(rings(a, True), order)
            z = match(rings(a, False), exact)
            if int(u > 0) != old["oriented"] or int(z > 0) != old["exact"] or z > u:
                raise ValueError("Different correspondence")
            known[key] = {
                "kind": int(u >= 2),
                "direction": int(u >= 3),
                "full": int(u == 4),
                "common": int(z == 4),
            }
        out[m] = {
            "valid": 1,
            "oriented": old["oriented"],
            "exact": old["exact"],
            "pairs": r["pairs"],
            "fallback": r["misses"].get(m, 0),
            "changed": int(codes[m] != codes["original"]),
            "different": different,
            **known[key],
        }
    if any(old[k] != out["original"][k] for k in METRICS):
        raise ValueError("Different original verdict")
    return out


def rows(root, paired, refs, ids):
    path = root / model.STUDY
    scorepath = root / model.stage.model.STUDY / "grade"
    archive = model.stage.model.tr.check(scorepath, model.GRADE)
    if read(scorepath / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Mismatched references")
    folders = []
    for flag, receipt in enumerate((BLIND, ASSISTED)):
        d = path / ("oracle" if flag else "execute")
        base.check(d, "all")
        folders.append(
            (model.archives(root, flag), (d, model.stage.model.tr.check(d, receipt)))
        )
    truth = cohort(paired, refs)
    for i in ids:
        k = f"case_{i:03d}.json"
        g = checked(scorepath, archive, i)
        t = truth[i - 1]
        ref = annotated(
            structure(json.loads(t["geometry_text"])), truth=expected(*reference(t))
        )
        order, exact = rings(ref, True), rings(ref, False)
        votes = []
        hashes = []
        for j, (original, commands) in enumerate(folders):
            p = checked(*original, i)
            d = checked(*commands, i)
            if (
                d["input"] != original[1][k]
                or d["input"] != g["oracle" if j else "input"]
                or set(p["plans"]) != set(d["plans"])
            ):
                raise ValueError("Different plans")
            hashes.append(commands[1][k])
            old = {str(t): a for t, a in enumerate(g["assisted"])} if j else g["scores"]
            votes.append(
                {
                    m: score(v, d["plans"][m], old[m], order, exact)
                    for m, v in p["plans"].items()
                }
            )
        yield {
            "rank": i,
            "input": hashes,
            "scores": votes[0],
            "assisted": votes[1],
            "gained": int(
                g["scores"]["local"]["oriented"]
                and not g["scores"]["unconditional"]["oriented"]
            ),
            **{k: g[k] for k in ("group", "novel", "unseen")},
        }


def decision(s):
    def r(m):
        return s["all", "local", m]

    a = r("joint")
    return {
        "reader": int(
            a["full"] >= max(r("original")["full"], r("frequency")["full"]) + 5
            and a["full"] > r("shift")["full"]
            and a["direction"] >= r("original")["direction"]
        ),
        "joint": int(a["full"] >= r("separate")["full"] + 5),
    }


def tables(data):
    scores = {}
    pairs = []
    for tag, n in {**SUPPORT, "gained": 28}.items():
        sub = [r for r in data if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Denominator drift")
        for arm in model.ARMS:
            matrices = {}
            for m in model.METHODS:
                values = [r["scores"][arm][m] for r in sub]
                scores[tag, arm, m] = {
                    "support": tag,
                    "arm": arm,
                    "method": m,
                    "n": n,
                    **{k: sum(r[k] for r in values) for k in values[0]},
                }
                matrices[m] = np.array([[r[k] for k in METRICS] for r in values])
            for other in model.METHODS:
                if other == "joint":
                    continue
                diff = matrices["joint"] - matrices[other]
                intervals = cluster([r["group"] for r in sub], diff)
                for k, col, ci in zip(METRICS, diff.T, intervals, strict=True):
                    pairs.append(
                        {
                            "support": tag,
                            "arm": arm,
                            "baseline": other,
                            "metric": k,
                            "gain": int((col > 0).sum()),
                            "loss": int((col < 0).sum()),
                            **{
                                q: ci[q]
                                for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                            },
                        }
                    )
    oracle = []
    options = [r["assisted"] for r in data if r["novel"]]
    for m in model.METHODS:
        oracle.append(
            {
                "method": m,
                "n": len(options),
                "choices": sum(map(len, options)),
                **{
                    k: sum(
                        any(p[m][k] for p in choices.values()) for choices in options
                    )
                    for k in ("valid", "oriented", "exact", *METRICS)
                },
            }
        )
    return {
        "contact_request_scores.csv": list(scores.values()),
        "contact_request_pairs.csv": pairs,
        "contact_request_ceiling.csv": oracle,
        "contact_request_gate.csv": [decision(scores)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full run required")
    out = root / model.STUDY / "grade"
    out.mkdir(exist_ok=True)
    base.check(out.parent / "execute", "all")
    stamp = {
        "code": digest(Path(__file__)),
        "blind": BLIND,
        "oracle": ASSISTED,
        "refs": digest(refs),
        "parent": model.stage.model.stamp(paired),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
