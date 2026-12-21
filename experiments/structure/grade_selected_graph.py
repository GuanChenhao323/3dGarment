"""Trace blind graph ranks and the consequences of a reference-assisted graph hit."""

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

from experiments.structure import draw_contact_programs as study
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_position_drawings as grade
from experiments.structure import select_contact_graph as model
from sewable.gen.stitch_program import compact

stage = model.stage
draw = study.draw
verify = model.graphs.verify
STUDY = model.STUDY + "/grade"
SELECT = "4a5afcda1069d07233810a925bbbb192ae5912c3b7f0f90c96ae58b84a2ab308"
GRADE = "349687d8616952c717ddc43e93c93aeff90ba483c495bb2b3af6cb135c590ffd"
METHODS = ("coupled", "prior", *model.METHODS)
HEADS = ("free", "direct")
ORDER = ("graph", "oriented", "exact", "kind", "direction", "full", "common")
METRICS = (
    "valid",
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "complete",
    "t2",
    "verified",
    "full_rule",
    "self_pass",
    "joint",
    "exact_joint",
    "t1_fail",
)


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "select": SELECT,
        "source": model.protocol(paired, features),
        "outcomes": GRADE,
        "traces": stage.protocol(paired, refs),
        "solver": study.stamp(paired),
        "grader": digest(Path(grade.__file__)),
        "weights": draw.ORIGINAL,
    }


def context(features, data, serial, plain, root, paired, relations, fit, vectors):
    frozen = root / "draw/protocol.json"
    if digest(frozen) != draw.ORIGINAL or read(frozen)["weights"][:4] != [
        digest(p / "done.json") for p in (plain, relations, fit, vectors)
    ]:
        raise ValueError("Wrong weights")
    net, x, cfg = draw.backbone(features, data, serial, plain, "val")
    recv, short = draw.receivers(fit, cfg, plain, relations, False)
    vec, small = draw.control(vectors, cfg, plain, relations, fit)
    if short or small or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Changed inputs")
    return net, x, draw.heads(relations, plain, cfg), recv["independent"], vec


def project(ctx, i, plan, ref, exact):
    if "failure" in plan:
        return {"failure": plan["failure"]}
    q = plan["partners"]
    codes = {
        "equal": [0] * len(q["operations"]),
        "mode": plan["source"]["mode"],
        "program": q["operations"],
    }
    net, x, cls, recv, _ = ctx
    d = draw.render_choice(net, x[i - 1 : i], cls, recv, q["actions"], i, 1.1)[
        "drawing"
    ]
    out = {}
    for m, entry in (
        ("direct", draw.solve(d, codes)),
        ("free", draw.generate(ctx, i, q["actions"], codes, True)),
    ):
        scores, proof = grade.evaluate(entry, ref, exact)
        out[m] = {"entry": entry, "scores": scores, "proof": proof}
    return out


def rankings(r, d, new, coupled):
    pool = stage.choices(new, d)["star"]
    n = len(d["original"])
    idx = {compact(obj): j for j, obj in enumerate(pool)}
    if len(idx) != len(pool):
        raise ValueError("Duplicate proposals")
    ranks = {
        "coupled": [idx[compact(coupled)]],
        "prior": [idx[compact(new["graphs"][new["first"]["star"]])]],
    }
    for t in model.METHODS:
        ids = r["ranks"][t]
        if sorted(ids) != list(range(n if t == "original" else len(pool))):
            raise ValueError("Incomplete ranking")
        if ids != sorted(
            ids, key=lambda j, t=t: (-r["scores"][t][j], compact(pool[j]))
        ):
            raise ValueError("Priority drift")
        ranks[t] = ids
    return pool, ranks


def measures(ranks, matches):
    out = {}
    for t, ids in ranks.items():
        hits = [j + 1 for j, h in enumerate(ids) if matches[h]["graph"]]
        out[t] = {
            **{k: matches[ids[0]][k] for k in stage.prior.FIELDS},
            "first_hit": min(hits, default=0),
            "four": int(any(j <= 4 for j in hits)),
            "sixteen": int(any(j <= 16 for j in hits)),
            "available": int(bool(hits)),
        }
    return out


def rows(
    features, data, serial, plain, root, paired, relations, fit, vectors, refs, ids
):
    torch.use_deterministic_algorithms(True)
    archives = []
    for name, h, stamp in (
        (model.STUDY, SELECT, model.protocol(paired, features)),
        (model.model.STUDY, stage.DRAW, model.model.protocol(paired)),
        (model.graphs.STUDY, stage.prior.DRAW, model.graphs.protocol(paired)),
        (model.graphs.src.model.STUDY + "/execute", model.graphs.src.GEN, None),
        (stage.STUDY, GRADE, stage.protocol(paired, refs)),
    ):
        v = verify(root / name, h)
        if stamp is not None and read(v[0] / "protocol.json") != stamp:
            raise ValueError("Protocol mismatch")
        archives.append(v)
    truth = cohort(paired, refs)
    ctx = context(features, data, serial, plain, root, paired, relations, fit, vectors)
    for i in ids:
        key = f"case_{i:03d}.json"
        r, new, d, b, g = [checked(*v, i) for v in archives]
        sources = [v[1][key] for v in archives]
        if (
            r["input"] != sources[1:3]
            or new["input"] != sources[2]
            or d["input"] != sources[3]
            or g["input"][:2] != sources[1:3]
        ):
            raise ValueError("Source mismatch")
        pool, ranks = rankings(r, d, new, b["graphs"]["combined"]["coupled"])
        ref = truth[i - 1]
        target = model.x.sizes(structure(json.loads(ref["geometry_text"])))
        matches = [
            model.graphs.src.prev.assess(model.x.unpack(v), target, target)
            for v in pool
        ]
        scores = measures(ranks, matches)
        if (
            scores["star"]["available"] != g["scores"]["star"]["graph"]
            or scores["prior"]["graph"] != g["scores"]["star_first"]["graph"]
        ):
            raise ValueError("Graph drift")
        row = {
            "rank": i,
            "input": sources,
            "scores": scores,
            **{k: g[k] for k in ("group", "unseen", "novel")},
        }
        if g["novel"]:
            hits = {
                compact(v) for v, x in zip(pool, matches, strict=True) if x["graph"]
            }
            if sorted(hits) != sorted(g["membership"]["star"]):
                raise ValueError("Missing correct proposal")
            row["positions"] = {
                m: [compact(pool[j]) for j in p] for m, p in ranks.items()
            }
            row["ordered"] = {s: g["assisted"][s] for s in sorted(hits)}
            row["geometry"] = {
                s: project(ctx, i, g["plans"][s], ref, row["ordered"][s]["exact"])
                for s in sorted(hits)
            }
        yield row


def choice(row, selector):
    keys = list(row["ordered"])
    if selector == "complete":
        return [s for s in keys if row["ordered"][s]["common"]]
    if selector == "all":
        return keys
    return [s for s in row["positions"][selector][:1] if s in row["ordered"]]


def decision(graph):
    z = {(r["support"], r["method"]): r["graph"] for r in graph}
    return {
        "advance": int(
            z["novel", "star"] >= z["novel", "coupled"] + 2
            and z["all", "star"] >= z["all", "coupled"]
            and z["novel", "star"] > max(z["novel", "pair"], z["novel", "shift"])
        )
    }


def tables(result):
    summary = []
    orders = []
    paths = []
    for tag, n in SUPPORT.items():
        rows = [v for v in result if tag == "all" or v[tag]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        for m in METHODS:
            summary.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{
                        k: sum(r["scores"][m][k] for r in rows)
                        for k in (*stage.prior.FIELDS, "four", "sixteen", "available")
                    },
                    "gain": sum(
                        r["scores"][m]["graph"] and not r["scores"]["coupled"]["graph"]
                        for r in rows
                    ),
                    "loss": sum(
                        not r["scores"][m]["graph"] and r["scores"]["coupled"]["graph"]
                        for r in rows
                    ),
                }
            )
    novel = [r for r in result if r["novel"]]
    for m in METHODS:
        for k in (1, 4, 16, 64):
            stats = {}
            for metric in ORDER:
                stats[metric] = sum(
                    any(
                        r["ordered"][s][metric]
                        for s in r["positions"][m][:k]
                        if s in r["ordered"]
                    )
                    for r in novel
                )
            rank = [
                j + 1
                for r in novel
                for j, s in enumerate(r["positions"][m])
                if s in r["ordered"] and r["ordered"][s]["common"]
            ]
            orders.append(
                {
                    "method": m,
                    "n": len(novel),
                    "budget": k,
                    "common_rank": min(rank, default=0),
                    **stats,
                }
            )
    for m in ("all", "complete", *METHODS):
        for head in HEADS:
            for k in grade.CONTROLS:
                values = [
                    [
                        r["geometry"][s][head]["scores"][k]
                        for s in choice(r, m)
                        if head in r["geometry"][s]
                    ]
                    for r in novel
                ]
                totals = {w: sum(any(x[w] for x in v) for v in values) for w in METRICS}
                paths.append(
                    {
                        "selection": m,
                        "head": head,
                        "method": k,
                        "n": len(novel),
                        "matched_graph": sum(bool(choice(r, m)) for r in novel),
                        "candidates": sum(len(choice(r, m)) for r in novel),
                        "decoded": sum(map(len, values)),
                        **totals,
                    }
                )
    return {
        "selected_graphs.csv": summary,
        "selected_order.csv": orders,
        "selected_geometry.csv": paths,
        "selected_gate.csv": [decision(summary)],
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    root,
    paired,
    relations,
    fit,
    vectors,
    refs,
    first,
    published,
):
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
        ids,
        rows(
            features,
            data,
            serial,
            plain,
            root,
            paired,
            relations,
            fit,
            vectors,
            refs,
            ids,
        ),
        strict=True,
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
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "root",
        "paired",
        "relations",
        "fit",
        "vectors",
        "refs",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
