"""Intervene on one stitch count while keeping Joint exact-cover scores fixed."""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA, tally
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from propose_bundle_graphs import FIT, Search
from scipy.sparse import csc_matrix, vstack
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_prefix_beam import METRICS
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_pair_readout import backbone


def total(p):
    return len(shape(p["actions"])[1])


def restricted(search):
    dec = copy(search)
    row = np.where(dec.is_panel, 0, dec.classes)
    dec.A = vstack([search.A, csc_matrix(row[None, :])], format="csc")
    dec.lo = np.r_[search.lo, 0.0]
    dec.hi = np.r_[search.hi, 0.0]
    return dec


def force(search, dec, z, base, count):
    fine, broad = search.costs(z)
    ids = np.asarray(base["picks"]) + search.offsets[:-1]
    replay = search.unpack(ids, fine, broad)
    if (
        replay["actions"] != base["actions"]
        or abs(replay["fine"] - base["regret"]) > 1e-5
    ):
        raise ValueError("Joint changed")
    if total(base) == count:
        return replay
    dec.lo[-1] = dec.hi[-1] = count
    ids, error = dec.next_plan(fine, np.empty((0, len(fine))), replay["fine"])
    if error:
        return {"error": error}
    result = dec.unpack(ids, fine, broad)
    if total(result) != count:
        raise ValueError("Count drift")
    return result


def tables(rows):
    scores = []
    pairs = []
    for tag, n in STRATA.items():
        group = [r["results"] for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Subgroup mismatch")
        if not group:
            continue
        for k in group[0]:
            scores.append(
                dict(
                    support=tag,
                    method=k,
                    n=len(group),
                    **{f: sum(g[k][f] for g in group) for f in (*METRICS, "changed")},
                )
            )
        for a, b in (
            ("forecast", "joint"),
            ("forecast", "degree"),
            ("reference", "joint"),
        ):
            metrics = ("incidence", "oriented", "exact")
            z = np.array([[g[a][f] - g[b][f] for f in metrics] for g in group])
            if a == "reference" and np.any(z < 0):
                raise ValueError("Lost a correct plan")
            for f, col, ci in zip(metrics, z.T, interval(z), strict=True):
                pairs.append(effect(tag, a, b, f, col, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


@torch.no_grad()
def run(features, data, serial, plain, archive, root, first, paired=None, refs=None):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if (paired is None) != (refs is None):
        raise ValueError("Need both grading sources")
    part = "first" if first else "all"
    mode = "grade_total" if refs else "forecast_total"
    out = root / mode
    plans = root / "plans_degree"
    m, pf = inputs(plans, "all", "plan_mask_degrees")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    fit = archive / "fit"
    if (
        digest(fit / "all/done.json") != FIT
        or m["paired"] != cfg["paired"]
        or len(x) != 500
    ):
        raise ValueError("Wrong inputs")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    logits = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    search = Search(keys, vocab)
    dec = restricted(search)
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "plan_mask_degrees",
                    "propose_bundle_graphs",
                    "boundary_bundles",
                    "grade_conditional_links",
                    "score_prefix_beam",
                    "score_coupled_images",
                    "score_anonymous_beam",
                    "stitch_topology",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
        },
        "plan": digest(Path("docs/stitch-total.md")),
        "plans": digest(plans / "all/done.json"),
        "fit": FIT,
    }
    script = Path(__file__).stem
    if refs:
        pred = root / "forecast_total"
        prior = root / "grade_degree"
        u, uf = inputs(pred, part, script)
        g, gf = inputs(prior, "all", "grade_mask_degrees")
        if (
            u != meta
            or digest(paired / "paired.json") != m["paired"]
            or g["refs"] != digest(refs)
            or g["archives"][0] != meta["plans"]
        ):
            raise ValueError("Different cohort")
        meta.update(
            refs=g["refs"],
            forecast=digest(pred / "protocol.json"),
            prior=digest(prior / "all/done.json"),
        )
        truth = cohort(paired, refs)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", script)[1]
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(plans, pf, i)["plans"]
        base = d["joint"]
        row = {"rank": i, "source": h, "input": pf[name]}
        if refs:
            forecast = checked(pred, uf, i)
            prior_row = checked(prior, gf, i)
            if forecast["input"] != pf[name] or prior_row["input"][0] != pf[name]:
                raise ValueError("Wrong rank")
            target = structure(json.loads(truth[i - 1]["geometry_text"]))
            count = len(target[1])
            ref = force(search, dec, logits[i - 1], base, count)
            if count == forecast["count"] and ref != forecast["plan"]:
                raise ValueError("Disagreement under identical counts")
            choices = {
                "joint": base,
                "degree": d["degree"],
                "forecast": forecast["plan"],
                "reference": ref,
            }
            results = {k: tally(p, target, base["actions"]) for k, p in choices.items()}
            for k in ("joint", "degree"):
                if any(prior_row["results"][k][f] != v for f, v in results[k].items()):
                    raise ValueError("Changed baseline")
            row.update(tags=prior_row["tags"], forecast=uf[name], results=results)
        else:
            count = total(d["degree"])
            ref = force(search, dec, logits[i - 1], base, count)
        row.update(count=count, plan=ref)
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print(mode, i, flush=True)
    finish(out, part, saved, tables(rows) if refs else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "archive", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--paired", type=Path)
    p.add_argument("--refs", type=Path)
    run(**vars(p.parse_args()))
