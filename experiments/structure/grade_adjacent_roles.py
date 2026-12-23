"""Audit conditional seam roles on fixed generated boundaries."""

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

from experiments.structure import full_readout as upper
from experiments.structure import predict_adjacent_roles as src
from sewable.gen.stitch_program import compact

base, cap, prior = src.base, upper.cap, upper.prior
STUDY = src.STUDY + "_grade"
PRED = "7f78525c7b84a91af0b27f7ab9ae025e5ef4ef67c843c91338cf4f759e16bf32"
PRIOR = "1369c402ea39257f27ae8a4dabd9350a5ae70fe7b5c7e24dc21ba6796480de8b"
UPPER = "38a544a68dd250f93a56611707eb0e29dcc3b8c379c0e9c6adf725d08e596219"
FIELDS = ("exact", "kind", "direction", "amount")
SETS = ("flat_first", "star_first", "flat", "star", "reserve")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": src.protocol(features, paired),
        "prior": upper.protocol(features, paired, refs),
        "receipts": [PRED, PRIOR, UPPER],
    }


def addresses(plan):
    result = []
    for (p, q, _), idx in src.model.image.groups(plan["stitches"]).items():
        for ordinal, (j, rev) in enumerate(idx, 1):
            if j != len(result) or rev:
                raise ValueError("Bad address")
            result.append((p, q, ordinal, plan["stitches"][j][2]))
    return result


def evaluate(plan, codes, choices, target, ceiling):
    keys = addresses(plan)
    if set(codes) != set(src.ARMS) or any(len(c) != len(keys) for c in codes.values()):
        raise ValueError("Missing command")
    raw = cap.grade.layout(plan)
    q = {}
    cache = {}
    for m in src.ARMS:
        ops = src.emit(keys, codes[m], choices)
        if m == "original" and ops != plan["operations"]:
            raise ValueError("Original drift")
        key = tuple(codes[m])
        if key not in cache:
            # A change of roles cannot rescue an impossible cyclic boundary.
            cache[key] = (
                0
                if q.get("original") == 0
                else match(rings(annotated(raw, ops=ops), False), target)
            )
        q[m] = cache[key]
        if (q[m] > 0) != (q["original"] > 0):
            raise ValueError("Layout drift")
        if (
            (q[m] >= 1 and not ceiling["shape"])
            or (q[m] >= 3 and not ceiling["roles"])
            or (q[m] >= 4 and not ceiling["medians"])
        ):
            raise ValueError("Exceeded supported commands")
    return q


def summarize(proofs, indices, outputs):
    result = {}
    for m in src.ARMS:
        level = max((proofs[j][m] for j in indices), default=0)
        result[m] = {k: int(level >= d) for d, k in enumerate(FIELDS, 1)}
        result[m]["changed"] = int(
            any(
                outputs[j]["roles"][m] != outputs[j]["roles"]["original"]
                for j in indices
            )
        )
    return result


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    layouts = ar(root, src.src.STUDY, src.src.protocol(features, paired), src.PRED)
    fixed = ar(root, src.reader.STUDY, src.reader.protocol(features, paired), src.FIXED)
    grades = ar(root, prior.STUDY, prior.protocol(features, paired, refs), PRIOR)
    bounds = ar(root, upper.STUDY, upper.protocol(features, paired, refs), UPPER)
    raw, bank = src.model.train(paired, 10000)
    opts = sorted({(p, src.model.untyped(v)) for p, v in raw})
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, layouts, fixed, grades, bounds
        y, a, b, g, h = [checked(*v, i) for v in archives]
        if (
            y["input"] != [layouts[1][f], fixed[1][f]]
            or [g["input"][0], g["input"][3]] != y["input"]
            or [h["input"][0], h["input"][3]] != [grades[1][f], fixed[1][f]]
        ):
            raise ValueError("Archive mismatch")
        choices = src.reader.unpack(b["entries"], bank)
        ref = truth[i - 1]
        gold = annotated(
            cap.old.structure(json.loads(ref["geometry_text"])),
            truth=cap.old.expected(*cap.old.reference(ref)),
        )
        target = rings(gold, False)
        outputs = y["outputs"]
        proofs = []
        for item in outputs:
            plan = src.model.assemble([opts[j] for j in item["ids"]], choices, False)
            proofs.append(evaluate(plan, item["roles"], choices, target, h["scores"]))
        if {j for ix in y["indexes"].values() for j in ix} != set(range(len(outputs))):
            raise ValueError("Unlinked prediction")
        scores = {}
        for m in src.PLANS:
            ix = y["indexes"][m]
            old = [r for group in g["proofs"][m] for r in group]
            for j, x, z in zip(ix, src.items(a, m), old, strict=True):
                if x["ids"] != outputs[j]["ids"] or any(
                    int(proofs[j]["original"] >= d) != z[col]
                    for d, col in enumerate(FIELDS, 1)
                    if col != "kind"
                ):
                    raise ValueError("Changed S92 layout or score")
            scores[m] = summarize(proofs, ix, outputs)
            if m != "reserve":
                scores[m + "_first"] = summarize(proofs, ix[:1], outputs)
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "proofs": proofs,
            "scores": scores,
            **{k: g[k] for k in ("group", "novel", "unseen")},
        }


def gate(full):
    x = full["flat_first"]
    a = x["adjacent"]
    types = a["kind"] >= x["original"]["kind"] + 5 and a["kind"] > max(
        x[k]["kind"] for k in ("size", "address")
    )
    retained = all(
        full[t]["adjacent"][k] >= full[t]["original"][k]
        for t in SETS[:2]
        for k in ("direction", "amount")
    )
    return {
        "types": int(types),
        "preserved": int(retained),
        "image": int(a["kind"] > max(x[k]["kind"] for k in ("shift", "structure"))),
        "draw": int(types and retained and a["amount"] >= x["original"]["amount"] + 3),
    }


def tables(result):
    out = []
    pairs = []
    cells = {}
    for tag, n in upper.earlier.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        cells[tag] = {}
        for t in SETS:
            head = {"subset": tag, "n": n, "layout": t}
            cells[tag][t] = {}
            for m in src.ARMS:
                v = [r["scores"][t][m] for r in part]
                cell = {k: sum(z[k] for z in v) for k in v[0]}
                cells[tag][t][m] = cell
                out.append({**head, "method": m, **cell})
            tests = [(m, k) for m in src.ARMS if m != "adjacent" for k in FIELDS[1:]]
            diff = np.array(
                [
                    [
                        r["scores"][t]["adjacent"][k] - r["scores"][t][m][k]
                        for m, k in tests
                    ]
                    for r in part
                ]
            )
            ci = cluster([r["group"] for r in part], diff)
            for (m, k), x, z in zip(tests, diff.T, ci, strict=True):
                pairs.append(
                    {
                        **head,
                        "control": m,
                        "metric": k,
                        "gain": int(sum(x > 0)),
                        "loss": int(sum(x < 0)),
                        **z,
                    }
                )
    return {
        "adjacent_roles.csv": out,
        "adjacent_roles_pairs.csv": pairs,
        "adjacent_roles_gate.csv": [gate(cells["all"])],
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
