"""Evaluate the frozen sewn-slot readers on the original Joint development lists."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from audit_ordered_instructions import annotated
from audit_seam_menus import SEALED
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_edge_budgets import hidden
from fit_stitch_address_table import config
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from rank_seam_probability import PLANS
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import merge_stars as star
from experiments.structure import paired_walk
from experiments.structure import sewn_addresses as core
from experiments.structure import star_assignment as assignment
from experiments.structure import study_merge_stars as src
from sewable.gen.stitch_program import compact

SPEC = Path("docs/degree-coverage.md")
PILOT = range(1, 9)
MODES = ("presence", "degree")
BONUS = np.log(4.0)


def classes(search, mode):
    if mode not in MODES:
        raise ValueError("Unknown mode")
    label = np.array(
        [
            -1 if not v else int(sum(bool(x) for x in v)) if mode == "degree" else 1
            for options in search.vocab
            for v in options
        ],
        dtype=int,
    )
    # IDs are local. Merge masks of equal degree only within one panel slot.
    return np.unique(
        np.column_stack((search.groups, label)), axis=0, return_inverse=True
    )[1].reshape(-1)


def adjusted(search, labels, fine, previous):
    seen = np.isin(labels, labels[np.concatenate(previous)])
    cost = fine - BONUS * (~seen & search.panels[search.groups])
    cost -= np.minimum.reduceat(cost, search.offsets[:-1])[search.groups]
    return cost


def generate(search, fine, broad, labels, first):
    choices = [first]
    stop = "width"
    while len(choices) < 4:
        masks = [np.isin(search.codes, search.codes[v]) for v in choices]
        cost = adjusted(search, labels, fine, choices)
        ids, err = search.next_plan(cost, masks, 0.0)
        if err:
            stop = err
            break
        choices.append(ids)
    return [search.unpack(v, fine, broad) for v in choices], stop


def predict(features, data, serial, plain, root, paired, ids):
    p = root / "edge_budget_plans"
    archive, idx = inputs(p, "all", "rank_edge_budgets")
    net, keys, vocab, x, cfg, _ = hidden(features, data, serial, plain, root, "val")
    if (
        not archive["paired"] == cfg["paired"] == digest(paired / "paired.json")
        or digest(p / "all/done.json") != PLANS
    ):
        raise ValueError("Wrong plans")
    with torch.no_grad():
        z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    banks, n = core.fit(g for _, _, g in base.rows(paired, "program", 0, 10000))
    if n != 301662:
        raise ValueError("Training drift")
    search = Search(keys, vocab)
    codes = {k: classes(search, k) for k in MODES}
    for i in ids:
        cs = checked(p, idx, i)["candidates"]
        if len(cs) != 4:
            raise ValueError("Wrong width")
        fine, broad = search.costs(z[i - 1])

        def describe(v, verify=False, fine=fine, broad=broad):
            ids = search.offsets[:-1] + np.asarray(v["picks"])
            back = search.unpack(ids, fine, broad)
            if back["actions"] != v["actions"] or abs(v["fine"] - back["fine"]) > 1e-5:
                raise ValueError("Model replay")
            g = core.restore(keys, vocab, v)
            q = core.decisions(g, banks)
            if verify and (
                g["stitches"] != v["links"]
                or q["votes"]["named"]["ops"] != v["codes"]["procedure"]
            ):
                raise ValueError("Changed original")
            return {"candidate": back, "plan": q}

        outputs = {
            "original": {"stop": "width", "items": [describe(v, True) for v in cs]}
        }
        first = search.offsets[:-1] + np.asarray(cs[0]["picks"])
        for k, labels in codes.items():
            choices, status = generate(search, fine, broad, labels, first)
            outputs[k] = {"stop": status, "items": [describe(v) for v in choices]}
            if outputs[k]["items"][0] != outputs["original"]["items"][0]:
                raise ValueError("Different first")
        yield {"rank": i, "plan": idx[f"case_{i:03d}.json"], "outputs": outputs}


def summarize(items, target):
    shape = (target[0], [(a, b, f) for a, (b, f, _) in target[1].items() if a < b])
    truth = star.extract(shape)
    gt = assignment.graph(truth)
    exact = star.contour_key(*shape)
    values = []
    drafts = {}
    for j, item in enumerate(items):
        v = item["plan"]
        g = src.stars(v["graph"])
        drafts[j] = g
        level = core.scores(v, target)["named"]
        matched = int(nx.is_isomorphic(assignment.graph(g), gt))
        full = int(star.contour_key(*star.assemble(g)) == exact)
        if matched < int(level > 0) or full > int(level > 0):
            raise ValueError("Level mismatch")
        values.append(
            {
                "graph": matched,
                "sewn": int(level > 0),
                "exact": full,
                "program": int(level >= 4),
                "level": level,
            }
        )
    cert = assignment.certificates(drafts, truth)["degree"]
    options = star.options(drafts)
    delta = sum(
        len({assignment.descriptor(s, "degree") for s in choices.values()}) - 1
        for choices in options.values()
    )
    hits = {k: max(v[k] for v in values) for k in ("graph", "sewn", "exact", "program")}
    if hits["graph"] and cert["miss"]:
        raise ValueError("Impossible match")
    return {
        "scores": {
            **hits,
            "degree": int(not cert["miss"]),
            "extra": delta,
            "width": len(items),
        },
        "items": values,
        "proof": cert,
    }


def grade(paired, root, refs, pred, ids):
    prev = root / "seam_mass_grade"
    meta, idx = inputs(prev, "all", "grade_seam_probability")
    if (
        digest(prev / "all/done.json") != SEALED
        or meta["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["inputs"][0] != PLANS
    ):
        raise ValueError("Baseline drift")
    files = read(pred / "all/done.json")["files"]
    truth = cohort(paired, refs)
    for i in ids:
        ref = truth[i - 1]
        old = checked(prev, idx, i)
        row = checked(pred, files, i)
        if row["plan"] != old["input"][0] or old["pick"]["joint"] != 0:
            raise ValueError("Unpaired")
        target = annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        outputs = {k: summarize(v["items"], target) for k, v in row["outputs"].items()}
        outputs["first"] = summarize(row["outputs"]["original"]["items"][:1], target)
        for s, b in zip(outputs["original"]["items"], old["options"], strict=True):
            if any(
                int(s["level"] >= j) != b[k]
                for j, k in enumerate(("oriented", "kind", "donor", "full"), 1)
            ):
                raise ValueError("Baseline changed")
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "outputs": outputs,
            **{k: old[k] for k in ("group", "novel", "unseen")},
        }


def tables(rows):
    totals = []
    pairs = []
    result = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        for mode in ("first", "original", *MODES):
            items = [r["outputs"][mode]["scores"] for r in sub]
            rec = {
                "support": tag,
                "mode": mode,
                "n": n,
                **{k: sum(z[k] for z in items) for k in items[0]},
            }
            totals.append(rec)
            result[tag, mode] = rec
        for mode in ("original", "presence"):
            for k in ("graph", "sewn", "exact", "program", "degree"):
                diff = [
                    r["outputs"]["degree"]["scores"][k]
                    - r["outputs"][mode]["scores"][k]
                    for r in sub
                ]
                pairs.append(
                    {
                        "support": tag,
                        "against": mode,
                        "metric": k,
                        "higher": diff.count(1),
                        "lower": diff.count(-1),
                        "net": sum(diff),
                    }
                )

    def diff(tag, k, ref="original"):
        return result[tag, "degree"][k] - result[tag, ref][k]

    keep = (
        diff("novel", "graph") >= 4
        and diff("unseen", "sewn") >= 3
        and min(diff("novel", "graph", "presence"), diff("unseen", "sewn", "presence"))
        > 0
        and diff("all", "program") >= -5
    )
    return {
        "degcover_counts.csv": totals,
        "degcover_pairs.csv": pairs,
        "degcover_gate.csv": [{"selector": int(keep)}],
    }


def run(features, data, serial, plain, root, paired, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "degree_coverage"
    out = study / stage
    out.mkdir(parents=True, exist_ok=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "plans": PLANS,
        "fit": config(paired),
        "implementation": [
            digest(Path(m.__file__))
            for m in (base, core, paired_walk, star, assignment, src)
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "fit_stitch_address_table",
                "cluster_plan_rules",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "fit_edge_budgets",
                "boundary_bundles",
                "decode_boundary_bundles",
                "propose_bundle_graphs",
                "stitch_topology",
            )
        ),
        "source": digest(root / "sewn_slots/predict/all/done.json"),
    }
    if stage == "predict":
        stream = predict(features, data, serial, plain, root, paired, ids)
    else:
        pred = study / "predict"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Prediction seal")
        stamp.update(
            pred=digest(pred / "all/done.json"), refs=digest(refs), baseline=SEALED
        )
        stream = grade(paired, root, refs, pred, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream, strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 50 == 0 or first:
            print(j, flush=True)
        if published or not first and j in PILOT:
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        if stage == "grade":
            rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("predict", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
