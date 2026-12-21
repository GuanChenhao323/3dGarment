"""Transfer generated contacts to the frozen cyclic endpoint and operation reader."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_spatial_contacts as graphs
from experiments.structure import evaluate_walk as base
from experiments.structure import free_positions as positions
from experiments.structure import transfer_neighbors as tr
from sewable.gen.stitch_program import compact

STUDY = "contact_programs"
SPEC = Path("docs/contact-image-programs.md")
GRADE = "02a3dfd93eff635ac21ae1edb05b5e1f380adfe0b8f327db9e18ab80b02f81e7"
ARMS = ("coupled", "local", "unconditional")
draw = graphs.prev.DRAW
x = graphs.x


def skeleton(obj):
    names, cn = x.unpack(obj)
    degree = Counter()

    def end(p):
        degree[p] += 1
        return (p, degree[p] - 1)

    links = [(end(p), end(q), 0) for (p, q), num in cn.items() for _ in range(num)]
    return {p: max(3, degree[p]) for p in sorted(names)}, links


def place(p, hist):
    masks = {}
    for k, u, r, orig in positions.layout(positions.named(p), p["operations"]):
        options = hist["degree"].get((k, len(u)))
        if not options:
            masks[k] = orig
        else:
            dummy = np.zeros((max(map(len, options)), 3))
            masks[k] = positions.choose(hist, k, u, r, orig, dummy)[0]["partners"]
    if sum(len(v) + 1 for v in masks.values()) > positions.LIMIT:
        return {"failure": "over_budget"}
    try:
        return positions.rebind(p, masks)
    except ValueError as e:
        if str(e) != "Too many open seams":
            raise
        return {"failure": "live_limit"}


def solve(obj, prior, state, links, logits, hist):
    graph = skeleton(obj)
    if not graph[0] or not graph[1]:
        return {"failure": "empty"}
    problem = tr.dec.Problem(prior, graph, state, links)
    try:
        initial = problem.solve("base")
    except ValueError as e:
        if "infeasible" not in str(e).lower():
            raise
        return {"failure": "infeasible"}
    result = problem.solve("neighbor", initial if "raw" in initial else None)
    if "actions" not in result:
        return result
    p = tr.draw.old.attach(
        prior.a, result.pop("choice"), result["actions"], result["ids"], logits, False
    )
    if x.sizes(positions.named(p)) != x.unpack(obj):
        raise ValueError("Different contact graph")
    q = place(p, hist)
    if "failure" in q:
        return q
    return {"source": p, "partners": q}


def stamp(paired):
    return {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "source": draw.protocol(paired),
        "gen": graphs.GEN,
        "transfer": digest(Path(tr.__file__)),
        "spatial": digest(Path(x.__file__)),
    }


def candidate_pool(row, labels):
    good = {}
    if labels["novel"]:
        for name in graphs.model.ARMS:
            for m, v in labels["data"][name]["scores"].items():
                if m != "shift" and v["graph"]:
                    obj = row["graphs"][name][m]
                    good[compact(obj)] = obj
    return [good[k] for k in sorted(good)]


@torch.no_grad()
def rows(features, data, serial, plain, root, paired, ids, oracle):
    images, files, _, fits, _ = tr.draw.prev.workspace(
        features, data, serial, plain, root, paired
    )
    a = tr.model.vocabulary(root)
    path = root / tr.model.STUDY
    rec = read(path / "all/done.json")
    if (
        digest(path / "all/done.json") != tr.FIT
        or digest(path / "all/table.json") != rec["table"]
        or rec["source"] != digest(path / "protocol.json")
        or read(path / "protocol.json")["code"] != digest(Path(tr.model.__file__))
    ):
        raise ValueError("Changed transition prior")
    prior = tr.dec.Prior(a, read(path / "all/table.json"))
    state, z = tr.draw.load_model(
        tr.draw.atom.Edges(images.size(1), a),
        root / tr.draw.atom.STUDY / "all/free.pt",
        fits["fits"]["free"]["weights"],
        images,
    )
    links = a.scores(z)[0].numpy().astype(float)
    pred = root / graphs.model.STUDY / "execute"
    archive = tr.check(pred, graphs.GEN)
    src = draw.archives(root, paired)
    hist, _ = positions.fit(data, paired, 10000)
    if oracle:
        labels = pred.parent / "grade"
        grades = tr.check(labels, GRADE)
        blind = root / STUDY / "execute"
        base.check(blind, "all")
        previous = read(blind / "all/done.json")["files"]
    for i in ids:
        key = f"case_{i:03d}.json"
        row = checked(pred, archive, i)
        p = draw.plans(src, i)
        if row["input"] != src[1][1][key] or checked(*src[0], i)["input"] != files[key]:
            raise ValueError("Wrong image")
        candidates = row["graphs"]["combined"]
        control = candidates["coupled"]
        if x.sizes(positions.named(p["source"])) != x.unpack(control):
            raise ValueError("Coupled graph drift")
        if oracle:
            g = checked(labels, grades, i)
            old = checked(blind, previous, i)
            if g["input"] != archive[key] or old["input"] != archive[key]:
                raise ValueError("Wrong proposals")
            todo = {str(t): obj for t, obj in enumerate(candidate_pool(row, g))}
            cache = {compact(candidates[m]): old["plans"][m] for m in ARMS}
        else:
            todo = {m: candidates[m] for m in ARMS}
            cache = {compact(control): {k: p[k] for k in ("source", "partners")}}
            if i in PILOT:
                q = place(p["source"], hist)
                if q["actions"] != p["partners"]["actions"]:
                    raise ValueError("Layout replay drift")
        plans = {}
        n = 0
        for k, obj in todo.items():
            h = compact(obj)
            if h not in cache:
                cache[h] = solve(
                    obj,
                    prior,
                    state[i - 1].numpy(),
                    links[i - 1],
                    z[i - 1].numpy(),
                    hist,
                )
                n += 1
            plans[k] = cache[h]
        yield {
            "rank": i,
            "input": archive[key],
            "plans": plans,
            "proposed": todo,
            "new": n,
        }


def run(features, data, serial, plain, root, paired, first, oracle):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / STUDY / ("oracle" if oracle else "execute")
    out.mkdir(parents=True, exist_ok=True)
    meta = stamp(paired)
    if oracle:
        blind = out.parent / "execute"
        if read(blind / "protocol.json") != meta:
            raise ValueError("Changed generation")
        meta.update(grade=GRADE, blind=digest(blind / "all/done.json"))
    if first:
        record_json(out / "protocol.json", meta)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != meta:
            raise ValueError("Protocol drift")
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    files = {}
    count = Counter()
    for i, r in zip(
        ids, rows(features, data, serial, plain, root, paired, ids, oracle), strict=True
    ):
        if i != r["rank"]:
            raise ValueError("Wrong image")
        f = out / f"case_{i:03d}.json"
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if not first and i in PILOT:
            if read(f) != obj:
                raise ValueError("Pilot drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        count["new"] += r["new"]
        for p in r["plans"].values():
            count[p.get("failure", "valid")] += 1
        if i % 100 == 0:
            print(i, count, flush=True)
    finish(out, part, files)
    print(oracle, part, count, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--oracle", action="store_true")
    run(**vars(p.parse_args()))
