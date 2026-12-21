"""Distinguish availability of a graph from choosing it without the reference."""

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

from experiments.structure import port_menus as menus
from experiments.structure import selected_structures as selected
from sewable.gen.stitch_program import compact

g = selected.g
base = selected.base
model = menus.model
STUDY = model.STUDY + "/menu_grade"
PRIOR = "9847d74dc743b6dc8e33e59fcc072454a2cf04a61409c226366d16f1128cdbd5"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "prior": PRIOR,
        "training": selected.protocol(features, paired, refs),
        "prediction": menus.protocol(features, paired),
    }


def pick(options, limit):
    return next((i for i, t in enumerate(options) if t[0] >= limit), 0)


def measure(options, lim, target):
    chosen = pick(options, lim)
    result = {
        "candidates": len(options),
        "distinct": len({t[0] for t in options}),
        "changed": int(chosen > 0),
        "has_new": int(options[chosen][0] >= lim),
    }
    for j, name in enumerate(("graph", "contour")):
        matches = [v[j] == target[j] for v in options]
        for n in (1, 2, 4):
            result[f"{name}_{n}"] = int(any(matches[:n]))
        result[name + "_chosen"] = int(matches[chosen])
        result[name + "_rise"] = int(matches[chosen] and not matches[0])
        result[name + "_fall"] = int(matches[0] and not matches[chosen])
    return result


def rows(features, root, paired, refs, ids):
    src = menus.drawing.sources(features, root, paired)
    folder = root / menus.STUDY
    parent = digest(folder / "all/done.json")
    pred = g.sp.verify(folder, parent)
    prior = g.sp.verify(root / selected.STUDY, PRIOR)
    if read(prior[0] / "protocol.json") != selected.protocol(
        features, paired, refs
    ) or read(folder / "protocol.json") != menus.protocol(features, paired):
        raise ValueError("Protocol drift")
    catalog = selected.catalog(paired, 10000)
    lim = catalog.limits()
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        reference = checked(*prior, i)
        original = checked(*src, i)
        p = checked(*pred, i)
        if list(lim) != reference["limits"] or p["input"] != src[1][key]:
            raise ValueError("Different inputs")
        target = catalog.index(
            selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        scores = {}
        for m in model.ARMS:
            menu = p["menus"][m]
            plans = [v["plan"] for v in menu["plans"]]
            if (
                not plans
                or plans[0] != original["plans"][m]
                or (len(plans) == 4) != (menu["stop"] == 0)
            ):
                raise ValueError("Invalid list")
            keys = [catalog.index(selected.layout.layout(v)) for v in plans]
            for j in (0, 1):
                prev = reference["scores"][m][j]
                gt = reference["target"][j]
                if (
                    (prev == gt) != (keys[0][j] == target[j])
                    or (prev < lim[j]) != (keys[0][j] < lim[j])
                    or (gt < lim[j]) != (target[j] < lim[j])
                ):
                    raise ValueError("S61 drift")
            scores[m] = {
                **measure(keys, lim[0], target),
                "exhausted": int(menu["stop"] == 2),
                "failed": int(menu["stop"] not in (0, 2)),
            }
        yield {
            "rank": i,
            "parent": parent,
            "input": [prior[1][key], pred[1][key]],
            "scores": scores,
            "novel": reference["novel"],
            "unseen": reference["unseen"],
            "familiar": not reference["novel"],
        }


def tables(result):
    out = []
    for tag, n in {**g.TAGS, "familiar": 458}.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Changed cohort")
        for m in model.ARMS:
            v = [r["scores"][m] for r in rows]
            out.append(
                {
                    "support": tag,
                    "n": n,
                    "method": m,
                    **{k: sum(x[k] for x in v) for k in v[0]},
                }
            )
    return {"port_menu_scores.csv": out}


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
