"""Compare named and nonisomorphic lists only after the independent S62 audit."""

import argparse
import json
from pathlib import Path

import torch
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import distinct_port_graphs as classes
from experiments.structure import grade_port_menus as baseline
from sewable.gen.stitch_program import compact

cert = classes.cert
model = classes.model
base = classes.base
layout = classes.topology.layout
graphs = layout.graphs
old = layout.old
g = layout.g
STUDY = model.STUDY + "/classes_grade"
METRICS = ("graph", "positions", "direction", "full", "common")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": classes.protocol(features, paired),
        "reference": baseline.protocol(features, paired, refs),
    }


def aggregate(values, indices):
    return {k: max((values[j][k] for j in indices), default=0) for k in METRICS}


def assess(first, item, target):
    plans = item["plans"]
    if plans[: len(first)] != first:
        raise ValueError("Prefix changed")
    if item["keep"] != classes.filter_list(plans, classes.topology.Catalog()):
        raise ValueError("Not the first representatives")
    named = range(len(first))
    keep = item["keep"]
    scores = {
        j: layout.score(plans[j]["plan"], target)
        for j in sorted(set(named) | set(keep))
    }
    a = aggregate(scores, named)
    b = aggregate(scores, keep)
    if a["graph"] > b["graph"]:
        raise ValueError("Omitted graph")
    return {"named": a, "distinct": b, "scores": {str(j): v for j, v in scores.items()}}


def rows(features, root, paired, refs, ids):
    src = classes.archives(root, features, paired)
    folder = root / classes.STUDY
    if read(folder / "protocol.json") != classes.protocol(features, paired):
        raise ValueError("Wrong protocol")
    for part in ("first", "all"):
        base.check(folder, part)
    files = read(folder / "all/done.json")["files"]
    if any(
        files[f"case_{i:03d}.json"]
        != read(folder / "first/done.json")["files"][f"case_{i:03d}.json"]
        for i in PILOT
    ):
        raise ValueError("Pilot changed")
    # The comparison must already exist. Calling audit recomputes and checks it.
    proof = root / cert.STUDY / "all/comparisons.json"
    if not proof.exists():
        raise ValueError("S63 full audit pending")
    receipt = digest(proof)
    cert.audit(features, root, paired, "all")
    prior = g.sp.verify(root / classes.topology.STUDY, baseline.PRIOR)
    if read(prior[0] / "protocol.json") != classes.topology.protocol(
        features, paired, refs
    ):
        raise ValueError("Support drift")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        row = checked(folder, files, i)
        pred = checked(*src, i)
        flags = checked(*prior, i)
        if row["input"] != src[1][key]:
            raise ValueError("Wrong parent")
        ref = truth[i - 1]
        ground = annotated(
            old.structure(json.loads(ref["geometry_text"])),
            truth=old.expected(*old.reference(ref)),
        )
        target = (
            ground,
            graphs.network(graphs.s.bundles(ground)),
            rings(ground, True),
            rings(ground, False),
        )

        scores = {
            m: assess(pred["menus"][m]["plans"], row["menus"][m], target)
            for m in model.ARMS
        }
        yield {
            "rank": i,
            "audit": receipt,
            "input": [files[key], prior[1][key]],
            "scores": scores,
            **{k: flags[k] for k in ("unseen", "novel")},
        }


def tables(result):
    summary = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        for m in model.ARMS:
            for k in METRICS:
                pairs = [
                    (r["scores"][m]["named"][k], r["scores"][m]["distinct"][k])
                    for r in rows
                ]
                summary.append(
                    {
                        "support": tag,
                        "n": n,
                        "method": m,
                        "metric": k,
                        "named": sum(a for a, _ in pairs),
                        "distinct": sum(b for _, b in pairs),
                        "rise": sum(b > a for a, b in pairs),
                        "fall": sum(a > b for a, b in pairs),
                    }
                )
    gates = []
    for m in model.ARMS:
        data = {(r["support"], r["metric"]): r for r in summary if r["method"] == m}
        novel = data["novel", "graph"]["rise"]
        loss = data["all", "positions"]["fall"]
        gates.append(
            {
                "method": m,
                "new_graph_gains": novel,
                "contour_losses": loss,
                "prioritize": int(novel >= 3 and loss <= 1),
            }
        )
    return {"port_class_hits.csv": summary, "port_class_gate.csv": gates}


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
