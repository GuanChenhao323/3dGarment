"""Check matched layouts, reader swaps and original common seam failures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_graph_reserve as graph
from experiments.structure import grade_role_tree as old
from experiments.structure import predict_visual_cross as src
from experiments.structure import reader_overlap as overlap
from sewable.gen.stitch_program import compact

base, cap = old.base, old.cap
STUDY = src.STUDY + "_grade"
PRED = "ff109a541f7e520c445822a707ac59390829774956b9ffcb5bc10fa4ccff2585"
GIVEN = "03f53b68699edfeeed0f69f8ed6e35aead35e41e52ce6a17073e128538cd6db7"
PREV = "5b2d1406531c9ddec42d12195f3143a774f083a3e2467ff3b8c0186dbfb5b4d4"
SHARED = "1050f5eaf7de5c9bb9f67a9509ea321588ef2ba898d1a35bbbef34d2b0bfcae6"
FIELDS = ("graph", "exact", "kind", "direction", "amount")
ALIGNED = src.LAYOUTS
SETS = (*ALIGNED, "supplied")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "graph": digest(Path(graph.__file__)),
        "autonomous": src.protocol(features, paired),
        "supplied": src.protocol(features, paired, True),
        "reference": digest(refs),
        "inputs": [PRED, GIVEN, PREV, SHARED],
    }


def archive(root, module, receipt):
    folder = root / module.STUDY
    path = folder / "all/done.json"
    if (
        digest(path) != receipt
        or read(path)["source"] != digest(folder / "protocol.json")
        or read(folder / "protocol.json")["code"] != digest(Path(module.__file__))
    ):
        raise ValueError("Changed sealed archive")
    return folder, read(path)["files"]


def domain(obj, bank, ops):
    check = {}
    stitches = [[list(a), list(b), f] for a, b, f in obj[1]]
    if set(ops) != set(src.ARMS) or any(len(v) != len(stitches) for v in ops.values()):
        raise ValueError("Missing roles")
    for (p, q, _), idx in src.model.image.groups(stitches).items():
        for d, (j, rev) in enumerate(idx, 1):
            key = (p, q, d, stitches[j][2])
            codes = {
                c: src.model.image.emit(c, t, rev) for c, t in bank[key][1].items()
            }
            if any(v[j] not in codes.values() for v in ops.values()):
                raise ValueError("Unsupported action")
            check[j] = {old.old.role_kind(c) for c in codes}
    return check


def generate(item, opts, bank, target, verify, goal):
    if not item["ids"]:
        if any(item["ops"].values()):
            raise ValueError("Commands without layout")
        return {m: dict.fromkeys(FIELDS, 0) for m in src.ARMS}
    plan = src.model.assemble([opts[t] for t in item["ids"]], bank, False)
    raw = cap.grade.layout(plan)
    domain(raw, bank, item["ops"])
    g = int(verify.index(raw) == goal)
    scores = {}
    seen = {}
    for m in src.ARMS:
        ops = item["ops"][m]
        key = compact(ops)
        if key not in seen:
            seen[key] = match(rings(annotated(raw, ops=ops), False), target) if g else 0
        q = seen[key]
        scores[m] = {
            "graph": g,
            **{k: int(q >= d) for d, k in enumerate(FIELDS[1:], 1)},
        }
    if len({z["exact"] for z in scores.values()}) != 1:
        raise ValueError("Layout drift")
    return scores


def bounds(scores, proofs, previous):
    out = {}
    for tag, pairs in (
        ("own", [(m, m) for m in ALIGNED]),
        ("cross", [(p, m) for p in ALIGNED for m in ALIGNED]),
        ("layout", [(p, "mean") for p in ALIGNED]),
        ("reader", [("mean", m) for m in ALIGNED]),
        ("supplied", [("supplied", m) for m in ALIGNED]),
    ):
        for k in FIELDS[2:]:
            out[tag + "_" + k] = max(scores[p][m][k] for p, m in pairs)
    best = [max(z) for z in zip(*(proofs[m] for m in ALIGNED), strict=True)]
    union = [max(v, t) for v, t in zip(best, previous, strict=True)]
    for d, k in enumerate(FIELDS[2:], 2):
        for name, values in (("seam", best), ("previous", previous), ("union", union)):
            out[name + "_" + k] = int(min(values, default=4) >= d)
        out["recovered_" + k] = out["union_" + k] - out["previous_" + k]
    out["shared_seams"] = previous.count(1)
    out["rescued_seams"] = previous.count(1) - union.count(1)
    for m in ALIGNED:
        out[m + "_rescued"] = sum(
            t == 1 and v > 1 for t, v in zip(previous, proofs[m], strict=True)
        )
    return out


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    supplied = ar(root, src.SUPPLIED, src.protocol(features, paired, True), GIVEN)
    prior = archive(root, old, PREV)
    shared = archive(root, overlap, SHARED)
    original = archive(root, src.direct, src.PRED)
    raw, bank = src.model.train(paired, 10000)
    opts = sorted({(p, src.model.untyped(v)) for p, v in raw})
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, supplied, prior, shared, original
        y, z, a, b, x = [checked(*v, i) for v in archives]
        if (
            y["input"] != original[1][f]
            or a["input"][2] != y["input"]
            or b["input"] != prior[1][f]
            or any(a[k] != b[k] for k in ("group", "unseen", "novel"))
        ):
            raise ValueError("Inconsistent inputs")
        ref = truth[i - 1]
        obj = cap.old.structure(json.loads(ref["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(ref)))
        target = rings(gold, False)
        verify = graph.Verify()
        goal = verify.index(obj)
        scores = {}
        stats = {}
        for p in ALIGNED:
            item = y["outputs"][p]
            scores[p] = generate(item, opts, bank, target, verify, goal)
            stats[p] = {
                "cap": item["limit"],
                "empty": int(not item["ids"]),
                "nodes": item["nodes"],
            }
        if y["outputs"]["mean"]["ids"] != x["outputs"][x["indexes"]["flat"][0]]["ids"]:
            raise ValueError("Wrong baseline state")
        if any(
            scores["mean"]["mean"][k] != v
            for k, v in a["scores"]["flat"]["direct"].items()
        ):
            raise ValueError("Wrong baseline scores")
        allowed = domain(obj, bank, z["ops"])
        proofs = {}
        counts = {}
        scores["supplied"] = {}
        stats["supplied"] = {"cap": 0, "empty": 0, "nodes": 0}
        for m in src.ARMS:
            val, counts[m], proofs[m] = old.old.evaluate(
                obj, gold, z["ops"][m], allowed
            )
            scores["supplied"][m] = {
                "graph": 1,
                "exact": 1,
                **{k: val[k] for k in FIELDS[2:]},
            }
        if (
            proofs["mean"] != a["proofs"]["direct"]
            or counts["mean"] != a["counts"]["direct"]
        ):
            raise ValueError("Changed supplied predictions")
        limits = bounds(scores, proofs, b["best"])
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "stats": stats,
            "proofs": proofs,
            "counts": counts,
            "limits": limits,
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def gate(cells, limits):
    full = cells["all"]
    ref = full["mean", "mean"]
    out = {}
    for m in ALIGNED[1:]:
        z = full[m, m]
        out[m] = int(
            z["amount"] >= ref["amount"] + 5
            and z["exact"] >= ref["exact"] - 5
            and not z["cap"]
            and all(
                cells[t][m, m]["amount"] >= cells[t]["mean", "mean"]["amount"]
                for t in ("novel", "unseen")
            )
        )
    out["interaction"] = int(
        out["product"]
        and full["product", "product"]["amount"]
        > max(
            full[p, q]["amount"]
            for p, q in (("square", "square"), ("product", "shift"))
        )
    )
    out["shared"] = int(limits["novel"]["recovered_kind"] >= 5)
    out["localize"] = int(
        not out["product"] and limits["all"]["cross_amount"] >= ref["amount"] + 5
    )
    return out


def tables(result):
    out = []
    changes = []
    confusion = []
    limits = {}
    cells = {}
    for tag, n in old.old.prior.upper.earlier.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong cohort")
        head = {"subset": tag, "n": n}
        cells[tag] = {}
        limits[tag] = {
            **head,
            **{k: sum(r["limits"][k] for r in part) for k in part[0]["limits"]},
        }
        for m in src.ARMS:
            for t in old.old.KINDS:
                v = [r["counts"][m][t] for r in part]
                confusion.append(
                    {
                        **head,
                        "method": m,
                        "truth": t,
                        **{k: sum(x[k] for x in v) for k in v[0]},
                    }
                )
        for p in SETS:
            for m in src.ARMS:
                cell = {k: sum(r["scores"][p][m][k] for r in part) for k in FIELDS}
                cell.update(
                    {
                        k: sum(r["stats"][p][k] for r in part)
                        for k in ("cap", "empty", "nodes")
                    }
                )
                cells[tag][p, m] = cell
                out.append({**head, "layout": p, "reader": m, **cell})
        tests = [
            (p, m, "supplied" if p == "supplied" else "mean", "mean", k)
            for p in SETS
            for m in src.ARMS
            if (p, m) not in (("mean", "mean"), ("supplied", "mean"))
            for k in (FIELDS[2:] if p == "supplied" else FIELDS)
        ]
        tests.extend(
            ("product", "product", u, v, k)
            for u, v in (("product", "shift"), ("square", "square"))
            for k in FIELDS
        )
        diff = np.array(
            [
                [r["scores"][p][m][k] - r["scores"][u][v][k] for p, m, u, v, k in tests]
                for r in part
            ]
        )
        ci = cluster([r["group"] for r in part], diff)
        for (p, m, u, v, k), x, z in zip(tests, diff.T, ci, strict=True):
            changes.append(
                {
                    **head,
                    "layout": p,
                    "reader": m,
                    "base_layout": u,
                    "base_reader": v,
                    "metric": k,
                    "gain": int(sum(x > 0)),
                    "loss": int(sum(x < 0)),
                    **z,
                }
            )
    if limits["novel"]["previous_kind"] != 9:
        raise ValueError("S97 cohort drift")
    return {
        "visual_cross.csv": out,
        "visual_cross_pairs.csv": changes,
        "visual_cross_confusion.csv": confusion,
        "visual_cross_limits.csv": list(limits.values()),
        "visual_cross_gate.csv": [gate(cells, limits)],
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
