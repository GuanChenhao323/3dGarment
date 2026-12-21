"""Verify contact substitutions and their signed orders on the development split."""

import argparse
import json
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

from experiments.structure import grade_selected_graph as old
from experiments.structure import substitute_contacts as model
from sewable.gen.stitch_program import compact

prior = model.prior
graphs = model.graphs
x = model.x
decoder = prior.decoder
tr = prior.tr
base = prior.base
STUDY = model.STUDY + "/grade"
DRAW = "cd4b1be40125a0cfe1a4ecf803dd58b4b6adaf315851bc920950c78416f7c7cf"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "model": model.protocol(paired, features),
        "previous": prior.protocol(paired, refs),
        "grade": old.GRADE,
    }


def check(pools, target):
    cache = {}
    stats = {}
    hits = {}
    for m, items in pools.items():
        keys = list(map(compact, items))
        for key, obj in zip(keys, items, strict=True):
            if key not in cache:
                cache[key] = graphs.src.prev.assess(x.unpack(obj), target, target)
        stats[m] = {
            "size": len(keys),
            **{k: int(any(cache[t][k] for t in keys)) for k in prior.prior.FIELDS},
        }
        hits[m] = [k for k in keys if cache[k]["graph"]]
    return stats, hits


def ceiling(original, opts, target):
    _, votes = graphs.fields(original)
    size = len(target[0])
    total = sum(target[1].values())
    distinct = len(target[1])
    roster = any(len(obj["panels"]) == size for obj in original)
    for parent in original:
        if len(parent["panels"]) != size:
            continue
        for g in model.changes(parent, opts, votes):
            if len(g["links"]) != distinct or sum(v for _, _, v in g["links"]) != total:
                continue
            if graphs.src.prev.assess(x.unpack(g), target, target)["graph"]:
                return {"count": 1, "candidate": g}
    return {"count": int(roster), "candidate": None}


def matched(pools):
    # Truncate the same stored sequence to the number Star actually emitted.
    size = len(pools["star"])
    return {**pools, **{m + "_matched": pools[m][:size] for m in model.METHODS}}


def rows(features, data, serial, plain, root, paired, refs, ids):
    torch.use_deterministic_algorithms(True)
    archives = []
    for name, h, stamp in (
        (model.STUDY, DRAW, model.protocol(paired, features)),
        (prior.model.STUDY, prior.DRAW, prior.model.protocol(paired)),
        (graphs.STUDY, prior.prior.DRAW, graphs.protocol(paired)),
        (prior.STUDY, old.GRADE, prior.protocol(paired, refs)),
        (prior.prior.STUDY, prior.CEILING, prior.prior.protocol(paired, refs)),
        (graphs.src.model.STUDY + "/execute", graphs.src.GEN, None),
    ):
        v = graphs.verify(root / name, h)
        if stamp is not None and read(v[0] / "protocol.json") != stamp:
            raise ValueError("Changed input")
        archives.append(v)
    opts = model.classes(paired, 10000)
    truth = cohort(paired, refs)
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
    weights = tr.dec.Prior(a, read(path / "all/table.json"))
    state, z = tr.draw.load_model(
        tr.draw.atom.Edges(images.size(1), a),
        root / tr.draw.atom.STUDY / "all/free.pt",
        fits["fits"]["free"]["weights"],
        images,
    )
    links = a.scores(z)[0].numpy().astype(float)
    src = decoder.draw.archives(root, paired)
    hist, _ = decoder.positions.fit(data, paired, 10000)
    for i in ids:
        key = f"case_{i:03d}.json"
        new, r, d, prev, cap, spatial = [checked(*path, i) for path in archives]
        inputs = [v[1][key] for v in archives]
        if (
            new["input"] != inputs[1:3]
            or prev["input"] != [inputs[1], inputs[2], inputs[4]]
            or cap["input"] != inputs[2]
            or d["input"] != inputs[5]
            or spatial["input"] != src[1][1][key]
            or checked(*src[0], i)["input"] != files[key]
        ):
            raise ValueError("Unpaired outputs")
        ref = truth[i - 1]
        target = x.sizes(structure(json.loads(ref["geometry_text"])))
        pools = model.pools(new, prior.choices(r, d)["star"])
        scores, hits = check(matched(pools), target)
        if scores["star"] != prev["scores"]["star"]:
            raise ValueError("Wrong pool")
        added = len(new["ranking"]["joint"])
        row = {
            "rank": i,
            "input": inputs,
            "scores": scores,
            "examined": new["available"],
            "added": added,
            "displaced": len(pools["star"]) + added - len(pools["joint"]),
            **{k: prev[k] for k in ("group", "novel", "unseen")},
        }
        if prev["novel"]:
            if hits["star"] != prev["membership"]["star"]:
                raise ValueError("Changed membership")
            plans = {k: prev["plans"][k] for k in hits["star"]}
            missing = not hits["star"]
            if missing != (cap["capacity"]["free"]["status"] == "absent"):
                raise ValueError("Missing graph classification")
            if missing:
                row["ceiling"] = ceiling(d["original"], opts, target)
                if any(hits.values()) and not row["ceiling"]["candidate"]:
                    raise ValueError("Unaccounted gain")
            for t in sorted(set().union(*hits.values())):
                if t not in plans:
                    plans[t] = decoder.solve(
                        json.loads(t),
                        weights,
                        state[i - 1].numpy(),
                        links[i - 1],
                        z[i - 1].numpy(),
                        hist,
                    )
            assisted, diagnosis = prior.evaluate_plans(ref, hits, plans)
            if diagnosis["star"] != prev["diagnosis"]["star"]:
                raise ValueError("Program drift")
            row.update(
                membership=hits, plans=plans, assisted=assisted, diagnosis=diagnosis
            )
        yield row


def decision(summary, diag):
    n = {(r["support"], r["method"]): r["graph"] for r in summary}
    v = {r["method"]: r for r in diag}
    j, b, p = v["joint"], v["star"], v["pair"]
    ok = (
        j["graph"] >= b["graph"] + 2
        and j["oriented"] > b["oriented"]
        and not j["common_loss"]
        and n["all", "joint"] >= n["all", "star"]
        and j["graph"] > v["shift"]["graph"]
    )
    better = (
        j["graph"] >= p["graph"]
        and j["oriented"] >= p["oriented"]
        and (j["graph"], j["oriented"]) != (p["graph"], p["oriented"])
    )
    return {
        "advance": int(ok),
        "neighborhood": int(better),
        "stop": int(max(j["oriented"], p["oriented"]) <= b["oriented"]),
    }


def paired(rows, source, m, k):
    pairs = [(r[source]["star"][k], r[source][m][k]) for r in rows]
    return {
        k + "_gain": sum(int(not a and b) for a, b in pairs),
        k + "_loss": sum(int(a and not b) for a, b in pairs),
    }


def tables(result):
    summary = []
    search = []
    for tag, n in SUPPORT.items():
        rows = [v for v in result if tag == "all" or v[tag]]
        if len(rows) != n:
            raise ValueError("Denominator")
        for m in rows[0]["scores"]:
            v = [r["scores"][m] for r in rows]
            summary.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(z[k] for z in v) for k in v[0]},
                    **paired(rows, "scores", m, "graph"),
                }
            )
        search.append(
            {
                "support": tag,
                "n": n,
                **{
                    k: sum(z[k] for z in rows)
                    for k in ("examined", "added", "displaced")
                },
                "empty": sum(not z["added"] for z in rows),
            }
        )
    rows = [r for r in result if r["novel"]]
    diag = []
    for m in rows[0]["diagnosis"]:
        v = [r["diagnosis"][m] for r in rows]
        row = {"method": m, "n": len(rows), **{k: sum(z[k] for z in v) for k in v[0]}}
        for k in ("graph", "oriented", "kind", "common"):
            row.update(paired(rows, "diagnosis", m, k))
        diag.append(row)
    miss = [r for r in rows if "ceiling" in r]
    bounds = {
        "missing": len(miss),
        "panel_count": sum(r["ceiling"]["count"] for r in miss),
        "reachable": sum(bool(r["ceiling"]["candidate"]) for r in miss),
        **{m: sum(r["scores"][m]["graph"] for r in miss) for m in model.METHODS},
    }
    return {
        "substitute_graphs.csv": summary,
        "substitute_search.csv": search,
        "substitute_order.csv": diag,
        "substitute_ceiling.csv": [bounds],
        "substitute_gate.csv": [decision(summary, diag)],
    }


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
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
    for i, r in zip(
        ids, rows(features, data, serial, plain, root, paired, refs, ids), strict=True
    ):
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
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
