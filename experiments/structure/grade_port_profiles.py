"""Check local and whole garment support after generating novel contact profiles."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import port_profiles as gen
from experiments.structure import port_recombine as test
from sewable.gen.stitch_program import compact

base = gen.base
prior = test.prior
g = test.g
STUDY = gen.STUDY + "_grade"
PRED = "2a952f5ea695d773466116807007afe7f81dfe01141a8b837f9ac4fef8cfc14d"
ARMS = ("original", "named", "profile")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "parent": gen.protocol(features, paired),
        "scorer": test.protocol(features, paired, refs),
        "pred": PRED,
    }


def assess(m, plans, raw, limits, nodes):
    cat = prior.selected.Catalog()
    target = cat.index(raw)
    ids = [cat.index(prior.selected.layout.layout(p)) for p in plans]
    if len({gen.cert.graph(p) for p in plans}) != len(plans):
        raise ValueError("Repeated named graph")
    rows = [test.messages(p, m == "typed") for p in plans]
    z = test.evaluate(
        rows, test.reference(raw), int(any(i[0] == target[0] for i in ids))
    )
    if z["full_truncated"] or z["relaxed_truncated"]:
        raise ValueError("Incomplete recombination")
    return {
        "graph": z["original"],
        "profiles": z["profile_bound"],
        "missing": z["missing"],
        "mix": z["full"],
        "contour": int(any(i[1] == target[1] for i in ids)),
        "candidates": len(plans),
        "short": int(len(plans) < 4),
        "limits": limits,
        "nodes": nodes,
    }


def rows(features, root, paired, refs, ids):
    src = g.sp.verify(root / gen.cert.STUDY, gen.SOURCE)
    pred = g.sp.verify(root / gen.STUDY, PRED)
    meta = g.sp.verify(root / prior.selected.STUDY, prior.PRIOR)
    for (p, _), spec in [
        (src, gen.cert.protocol(features, paired)),
        (pred, gen.protocol(features, paired)),
        (meta, prior.selected.protocol(features, paired, refs)),
    ]:
        if read(p / "protocol.json") != spec:
            raise ValueError("Changed source")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        a, b, c = [checked(*v, i) for v in (src, pred, meta)]
        if b["input"] != src[1][key]:
            raise ValueError("Source drift")
        raw = prior.selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        scores = {}
        for m in gen.model.ARMS:
            old = a["menus"][m]
            plans = [v["plan"] for v in old["plans"]]
            scores[m] = {"original": assess(m, plans, raw, old["stop"], old["nodes"])}
            for k in ARMS[1:]:
                r = b["menus"][m][k]
                if r["plans"][0] != plans[0]:
                    raise ValueError("Top plan changed")
                scores[m][k] = assess(m, r["plans"], raw, r["limits"], r["nodes"])
        yield {
            "rank": i,
            "input": [v[1][key] for v in (src, pred, meta)],
            "scores": scores,
            "novel": c["novel"],
            "unseen": c["unseen"],
        }


def decision(novel, all_rows):
    a, b, c = [novel[k] for k in ARMS]
    delta = c["graph"] - a["graph"]
    keep = all_rows["profile"]["contour"] - all_rows["original"]["contour"]
    return {
        "novel_gain": delta,
        "over_named": c["graph"] - b["graph"],
        "contour_change": keep,
        "advance": int(delta >= 3 and c["graph"] > b["graph"] and keep >= -1),
    }


def tables(result):
    out = []
    pairs = []
    for tag, n in g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Different cohort")
        for m in gen.model.ARMS:
            for k in ARMS:
                v = [r["scores"][m][k] for r in part]
                out.append(
                    {
                        "support": tag,
                        "method": m,
                        "policy": k,
                        "n": n,
                        **{j: sum(t[j] for t in v) for j in v[0]},
                    }
                )
            for a, b in [
                ("named", "original"),
                ("profile", "original"),
                ("profile", "named"),
            ]:
                for key in ("graph", "contour", "profiles", "mix"):
                    delta = [
                        r["scores"][m][a][key] - r["scores"][m][b][key] for r in part
                    ]
                    pairs.append(
                        {
                            "support": tag,
                            "method": m,
                            "policy": a,
                            "control": b,
                            "metric": key,
                            "n": n,
                            "rise": delta.count(1),
                            "fall": delta.count(-1),
                            "net": sum(delta),
                        }
                    )
    gate = []
    for m in gen.model.ARMS:
        gate.append(
            {
                "method": m,
                **decision(
                    *[
                        {
                            r["policy"]: r
                            for r in out
                            if r["method"] == m and r["support"] == tag
                        }
                        for tag in ("novel", "all")
                    ]
                ),
            }
        )
    return {
        "port_profiles.csv": out,
        "port_profiles_pairs.csv": pairs,
        "port_profiles_gate.csv": gate,
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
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
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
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
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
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
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
