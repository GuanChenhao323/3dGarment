"""Score one image-only assembly per input against frozen original and opportunity receipts."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import assemble_late as src
from experiments.structure import port_agreement as prev
from sewable.gen.stitch_program import compact

base = src.base
g = prev.g
selected = prev.prev.prior.selected
STUDY = src.STUDY + "_grade"
PRED = "950a1bcb915a9b887cc5dd23a2a091ca4e23add0b53d1fee91835da6d7617d8c"
PRIOR = "38f60aea043312fab3fbe11cbec989a0d7a3f7f10b45009f4c6fd323462aee6f"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "parent": src.protocol(features, paired),
        "opportunity": prev.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR],
    }


def compare(a, b, t, v):
    old = int(a[0] == t[0])
    new = int(b[0] == t[0])
    p = int(a[1] == t[1])
    q = int(b[1] == t[1])
    if old > v["full"] or new > v["unsigned"]:
        raise ValueError("Support mismatch")
    return {
        "base_graph": old,
        "graph": new,
        "graph_gain": new * (1 - old),
        "graph_loss": old * (1 - new),
        "base_contour": p,
        "contour": q,
        "contour_gain": q * (1 - p),
        "contour_loss": p * (1 - q),
        "opportunity": v["role"],
        "recovered": new * v["role"],
        "changed_graph": int(a[0] != b[0]),
        "changed_contour": int(a[1] != b[1]),
    }


def rows(features, root, paired, refs, ids):
    pred = g.sp.verify(root / src.STUDY, PRED)
    prior = g.sp.verify(root / prev.STUDY, PRIOR)
    inputs = g.sp.verify(root / src.src.STUDY, src.PRED)
    if read(pred[0] / "protocol.json") != src.protocol(features, paired) or read(
        prior[0] / "protocol.json"
    ) != prev.protocol(features, paired, refs):
        raise ValueError("Protocol drift")
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        a, b = [checked(*v, i) for v in (pred, prior)]
        if a["input"] != inputs[1][f]:
            raise ValueError("Layout drift")
        cat = selected.Catalog()
        target = cat.index(
            selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        scores = {}
        for m, pair in a["selected"].items():
            x, y = [pair[k] for k in ("control", "defer")]
            if (
                x["first"] != y["first"]
                or x["gain"]
                or (not y["gain"] and x["plan"] != y["plan"])
            ):
                raise ValueError("Baseline mismatch")
            u, v = [cat.index(selected.layout.layout(q["plan"])) for q in (x, y)]
            z = compare(u, v, target, b["scores"]["typed"][m])
            scores[m] = {
                **z,
                "higher_score": int(y["gain"] > 0),
                "cap": int(bool(x["limit"] or y["limit"])),
            }
        yield {
            "rank": i,
            "input": [pred[1][f], prior[1][f]],
            "scores": scores,
            "novel": b["novel"],
            "unseen": b["unseen"],
        }


def gate(all_rows, novel):
    return int(
        novel["graph"] - novel["base_graph"] >= 2
        and novel["recovered"] >= 2
        and all(all_rows[k] >= all_rows["base_" + k] for k in ("graph", "contour"))
    )


def tables(result):
    out = []
    for tag, n in g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Denominator drift")
        for k in ("named", "profile"):
            v = [r["scores"][k] for r in part]
            out.append(
                {
                    "support": tag,
                    "policy": k,
                    "n": n,
                    **{j: sum(t[j] for t in v) for j in v[0]},
                }
            )
    main = {z["support"]: z for z in out if z["policy"] == "named"}
    if (
        main["all"]["base_graph"],
        main["novel"]["base_graph"],
        main["all"]["base_contour"],
        main["novel"]["opportunity"],
    ) != (315, 3, 185, 7):
        raise ValueError("S61 or S72 baseline drift")
    return {
        "port_assemble_late.csv": out,
        "port_assemble_late_gate.csv": [
            {"policy": "named", "advance": gate(main["all"], main["novel"])}
        ],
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
