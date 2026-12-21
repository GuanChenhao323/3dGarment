"""Grade finite pools, then trace reference-selected graph hits through S27."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import rank_recombined as model
from sewable.gen.stitch_program import compact

prior = model.prior
graphs = prior.model
x = graphs.x
order = prior.order
decoder = order.model
tr = decoder.tr
STUDY = model.STUDY + "/grade"
DRAW = "cd25b6acb7e038192e1518dc301617b6b2922ee2ae616eb8a588504930350a66"
CEILING = "665d904f71da9c105150071e70ed6930d42b8038b1576b798fb751892900511c"
ARMS = ("original", "fixed", "free", *model.METHODS)
FIELDS = ("graph", *order.METRICS)


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "model": model.protocol(paired),
        "capacity": CEILING,
        "previous": prior.protocol(paired, refs),
        "oracle": order.ORACLE,
        "decoder": decoder.stamp(paired),
        "grade": digest(Path(order.__file__)),
        "fit": tr.FIT,
    }


def proof_graph(target, mapping):
    nodes, links = target
    return x.pack(
        {mapping[p] for p in nodes},
        Counter(
            {graphs.pair(mapping[p], mapping[q]): n for (p, q), n in links.items()}
        ),
    )


def choices(new, old):
    originals = old["original"]
    out = {m: v for m, v in prior.groups(old).items() if m in ARMS}
    for m in model.METHODS:
        values = originals + [new["graphs"][i] for i in new["extra"][m]]
        top = new["graphs"][new["first"][m]]
        if (
            top not in values
            or len(values) > graphs.BUDGET
            or len(values) != len({compact(v) for v in values})
        ):
            raise ValueError("Bad pool")
        out[m] = values
        out[m + "_first"] = [top]
    return out


def compare(pools, target, old):
    stats = {}
    hits = {}
    cache = {}
    for m, values in pools.items():
        for v in values:
            k = compact(v)
            if k not in cache:
                cache[k] = graphs.src.prev.assess(x.unpack(v), target, target)
        scores = [cache[compact(v)] for v in values]
        hits[m] = [
            compact(v) for v, z in zip(values, scores, strict=True) if z["graph"]
        ]
        stats[m] = {
            "size": len(values),
            **{k: int(any(t[k] for t in scores)) for k in prior.FIELDS},
        }
        if m in old["scores"] and stats[m] != old["scores"][m]:
            raise ValueError("Source drift")
        if (
            hits[m]
            and (
                old["capacity"]["free"]["status"]
                if m == "free"
                else old["capacity"]["fixed"]
            )
            != "found"
        ):
            raise ValueError("Contradiction")
    return stats, hits


def follow(target, old, hits, assisted, run):
    names, votes = graphs.fields(old["original"])
    membership = {k: list(hits[k]) for k in ARMS}
    proof = run["capacity"]["free"]
    membership["proof"] = []
    if proof["status"] == "found":
        if not prior.witness(target, proof["map"], names, votes):
            raise ValueError("Lost mapping")
        membership["proof"] = [compact(proof_graph(target, proof["map"]))]
    membership["union"] = sorted(set().union(*(membership[m] for m in ARMS)))
    membership["added"] = [] if membership["original"] else membership["union"]
    oldplans = {
        compact(v): assisted["plans"][k] for k, v in assisted["proposed"].items()
    }
    if sorted(oldplans) != sorted(membership["original"]):
        raise ValueError("Previous ceiling drift")
    return membership, oldplans


def evaluate_plans(ref, membership, plans):
    target = structure(json.loads(ref["geometry_text"]))
    v = annotated(target, truth=expected(*reference(ref)))
    ordered, exact = rings(v, True), rings(v, False)
    scores = {
        t: order.evaluate(p, json.loads(t), target, ordered, exact, 1)
        for t, p in plans.items()
    }
    results = {}
    for m, keys in membership.items():
        values = [scores[t] for t in keys]
        results[m] = {
            "candidates": len(values),
            "rejected": sum(1 - v["valid"] for v in values),
            **{k: int(any(v[k] for v in values)) for k in FIELDS},
        }
    return scores, results


def rows(features, data, serial, plain, root, paired, refs, ids):
    torch.use_deterministic_algorithms(True)
    archive = graphs.verify(root / model.STUDY, DRAW)
    orig = graphs.verify(root / graphs.STUDY, prior.DRAW)
    grades = graphs.verify(root / prior.STUDY, CEILING)
    for folder, stamp in (
        (archive[0], model.protocol(paired)),
        (grades[0], prior.protocol(paired, refs)),
    ):
        if read(folder / "protocol.json") != stamp:
            raise ValueError("Different sources")
    oracle = order.archives(root, paired)[1]
    spatial = graphs.verify(root / graphs.src.model.STUDY / "execute", graphs.src.GEN)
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
        r, d, g = [checked(*path, i) for path in (archive, orig, grades)]
        if not r["input"] == g["input"] == orig[1][key]:
            raise ValueError("Unpaired archive")
        ref = truth[i - 1]
        target = x.sizes(structure(json.loads(ref["geometry_text"])))
        stats, hits = compare(choices(r, d), target, g)
        row = {
            "rank": i,
            "input": [v[1][key] for v in (archive, orig, grades)],
            "scores": stats,
            "examined": r["examined"],
            "distinct": r["distinct"],
            **{k: g[k] for k in ("group", "novel", "unseen")},
        }
        if g["novel"]:
            assisted = checked(*oracle, i)
            input_row = checked(*spatial, i)
            if (
                not assisted["input"] == d["input"] == spatial[1][key]
                or input_row["input"] != src[1][1][key]
                or checked(*src[0], i)["input"] != files[key]
            ):
                raise ValueError("Image mismatch")
            membership, plans = follow(target, d, hits, assisted, g)
            for k in sorted(set().union(*membership.values())):
                if k not in plans:
                    plans[k] = decoder.solve(
                        json.loads(k),
                        weights,
                        state[i - 1].numpy(),
                        links[i - 1],
                        z[i - 1].numpy(),
                        hist,
                    )
            scores, diagnosis = evaluate_plans(ref, membership, plans)
            row.update(
                membership=membership, plans=plans, assisted=scores, diagnosis=diagnosis
            )
        yield row


def tables(result):
    summary = []
    search = []
    for tag, n in SUPPORT.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        for m in rows[0]["scores"]:
            v = [r["scores"][m] for r in rows]
            summary.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(z[k] for z in v) for k in v[0]},
                    "gain": sum(
                        r["scores"][m]["graph"] and not r["scores"]["fixed"]["graph"]
                        for r in rows
                    ),
                    "loss": sum(
                        not r["scores"][m]["graph"] and r["scores"]["fixed"]["graph"]
                        for r in rows
                    ),
                }
            )
        search.append(
            {
                "support": tag,
                "n": n,
                "examined": sum(r["examined"] for r in rows),
                "distinct": sum(r["distinct"] for r in rows),
                "at_limit": sum(r["examined"] == model.WIDTH for r in rows),
            }
        )
    novel = [r["diagnosis"] for r in result if r["novel"]]
    diag = []
    for m in novel[0]:
        diag.append(
            {
                "method": m,
                "n": len(novel),
                **{k: sum(r[m][k] for r in novel) for k in novel[0][m]},
            }
        )
    data = {r["method"]: r["graph"] for r in diag}
    gate = int(
        data["star"] >= data["fixed"] + 2
        and data["star"] > max(data["degree"], data["balanced"])
    )
    return {
        "ranked_graphs.csv": summary,
        "ranked_search.csv": search,
        "ranked_order.csv": diag,
        "ranked_gate.csv": [{"advance": gate}],
    }


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, refs)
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
