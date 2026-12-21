"""Score the spatial comparison and distinct multigraph opportunities."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from stitch_topology import structure

from experiments.structure import evaluate_contact_images as prev
from experiments.structure import evaluate_walk as base
from experiments.structure import spatial_contact_images as model
from sewable.gen.stitch_program import compact

GEN = "53efdedc8229223ff6cbe695ee86fae1fdfd2688466d058d8e499bb440a28ab6"
PROJECTED = "fd9188250826e919f323ab1dcc69138b92a1a6e744da00e69e2106ed64b14f09"
x = model.x


def rows(root, paired, refs, ids):
    pred = root / model.STUDY / "execute"
    files = prev.DRAW.study.prior.check(pred, GEN)
    earlier = root / x.STUDY
    labels = prev.DRAW.study.prior.check(earlier / "grade", PROJECTED)
    archive = prev.DRAW.study.prior.check(earlier / "execute", prev.GEN)
    if read(earlier / "grade/protocol.json")["refs"] != digest(refs):
        raise ValueError("Reference drift")
    truth = cohort(paired, refs)
    for i in ids:
        g = checked(earlier / "grade", labels, i)
        old = checked(earlier / "execute", archive, i)
        row = checked(pred, files, i)
        key = f"case_{i:03d}.json"
        if g["input"] != archive[key] or old["input"] != row["input"]:
            raise ValueError("Unpaired generation")
        target = x.sizes(structure(json.loads(truth[i - 1]["geometry_text"])))
        baseline = x.unpack(old["graphs"]["coupled"])
        cache = {}
        data = {}
        for name, plans in [*row["graphs"].items(), ("projection", old["graphs"])]:
            v = {m: x.unpack(plans[m]) for m in x.METHODS}
            prev.controls(v)
            if v["coupled"] != baseline:
                raise ValueError("Wrong baseline")
            z = {}
            for m, a in v.items():
                k = compact(plans[m])
                if k not in cache:
                    cache[k] = prev.assess(a, target, baseline)
                z[m] = cache[k]
            pool = [m for m in x.METHODS if m != "shift"]
            if name == "projection" and z != g["scores"]:
                raise ValueError("Different historical score")
            data[name] = {
                "scores": z,
                "pool": {k: int(any(z[m][k] for m in pool)) for k in prev.METRICS},
                "size": len({compact(plans[m]) for m in pool}),
            }
        union = {}
        for tag, names in (
            ("spatial", model.ARMS),
            ("combined_pool", (*model.ARMS, "projection")),
        ):
            choices = {
                compact((old["graphs"] if n == "projection" else row["graphs"][n])[m])
                for n in names
                for m in pool
            }
            union[tag] = {
                "size": len(choices),
                **{k: int(any(cache[h][k] for h in choices)) for k in prev.METRICS},
            }
        yield {
            "rank": i,
            "input": files[key],
            "data": data,
            "union": union,
            **{k: g[k] for k in ("unseen", "novel", "group")},
        }


def tables(rows):
    out = defaultdict(list)
    for name in model.ARMS:
        buf = [
            {**r["data"][name], **{k: r[k] for k in ("unseen", "novel", "group")}}
            for r in rows
        ]
        for f, values in prev.tables(buf).items():
            out["spatial_" + f].extend({"input": name, **v} for v in values)
    for tag, n in SUPPORT.items():
        part = [r for r in rows if tag == "all" or r[tag]]
        for label in ("spatial", "combined_pool"):
            out["spatial_contact_union.csv"].append(
                {
                    "input": label,
                    "support": tag,
                    "n": n,
                    **{
                        k: sum(r["union"][label][k] for r in part)
                        for k in ("size", *prev.METRICS)
                    },
                }
            )
    return out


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
        "prior": PROJECTED,
        "gen": GEN,
        "refs": digest(refs),
        "grader": digest(Path(prev.__file__)),
        "parent": prev.DRAW.protocol(paired),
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
