"""Independently grade changed image-guided drawings. Retain all unchanged cases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from anonymous_pattern import CLOSE, OPEN
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_count_reserve import METHODS, view
from grade_count_reserve import paired as comparison
from grade_role_amount import assess
from predict_stitch_program import digest, read, record_json
from score_contact_counts import joined, sources
from seam_fragments import signature

from sewable.gen.stitch_program import compact


def changed(job):
    i, p, ref, support, stamp, h = job
    evaluation = assess((p, ref, support == "seen", stamp, h))
    return i, view(p, evaluation, ref), evaluation


def check_levels(row, stats):
    for arm in ("original", "guided"):
        l = row[arm]["levels"]
        z = stats["metrics"][arm]
        for key in ("beam_graph", "beam_count", "signed", "unsigned"):
            if l[key] != z[key]:
                raise ValueError("Different search")
        if l["drawn"] and any(l[k] != z[k] for k in ("count", "graph")):
            raise ValueError("Different structure")
        if any(row[arm]["methods"][m]["complete"] > l["graph"] for m in METHODS):
            raise ValueError("Invalid full match")


def summary(rows):
    table = comparison([dict(**r, reserve=r["guided"]) for r in rows])
    for items in table.values():
        for row in items:
            if row.get("stage") == "reserve":
                row["stage"] = "guided"
    return table


def run(paired, refs, draw, grade, proposal, struct, prior, out, first, workers):
    if workers not in (1, 2):
        raise ValueError("One or two CPU workers")
    roots, files, hashes, cases = sources(paired, refs, draw, grade, proposal, out)
    sm, sf = inputs(struct, "all", "score_contact_counts")
    pm, pf = inputs(prior, "all", "grade_count_reserve")
    if sm["sources"] != hashes or pm["sources"][:2] != hashes[:2]:
        raise ValueError("Different archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "struct": digest(struct / "all/done.json"),
            "prior": digest(prior / "all/done.json"),
            "helpers": signature(
                (
                    *pm["helpers"],
                    "score_contact_counts",
                    "grade_count_reserve",
                    "grade_port_stream",
                    "compare_vertex_transfer",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    jobs = []
    items = {}
    labels = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        labels[i] = checked(struct, sf, i)
        if pilot and i <= 120:
            items[i] = checked(out, pilot["files"], i)
            continue
        d, g, p, ref = joined(i, roots, files, cases)
        old = checked(prior, pf, i)
        base = old["original"]
        if (
            g["support"] != old["support"]
            or g["support"] != labels[i]["support"]
            or labels[i]["changed"] != p["changed"]
            or any(
                base["methods"][m][k] != g["scores"][m][k]
                for m in METHODS
                for k in ("verified", "complete", "t2", "iou_ppm", "f1_ppm")
            )
        ):
            raise ValueError("Different baseline")
        row = {
            "rank": i,
            "source": stamp,
            "support": g["support"],
            "changed": p["changed"],
            "original": base,
        }
        if p["changed"]:
            jobs.append((i, p, ref, g["support"], stamp, files[2][name]))
        else:
            if d["entry"] != p["entry"]:
                raise ValueError("Unchanged plan with changed geometry")
            row.update(
                guided={
                    "levels": {
                        **base["levels"],
                        **{
                            k: labels[i]["metrics"]["guided"][k]
                            for k in ("beam_count", "beam_graph")
                        },
                    },
                    "methods": base["methods"],
                }
            )
            row["guided"]["levels"]["counts"] = len(
                {sum(OPEN <= t < CLOSE for t in v["actions"]) for v in p["beam"]}
            )
        items[i] = row
    print("changed to evaluate", len(jobs), flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for j, (i, v, evidence) in enumerate(pool.map(changed, jobs), 1):
            items[i].update(guided=v, proof=evidence)
            if j % 5 == 0:
                print(j, flush=True)
    rows = []
    output = {}
    for i, row in items.items():
        name = f"case_{i:03d}.json"
        check_levels(row, labels[i])
        if first or i > 120:
            record_json(out / name, json.loads(compact(row)))
        rows.append(row)
        output[name] = digest(out / name)
    finish(out, "first" if first else "all", output, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "proposal", "struct", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
