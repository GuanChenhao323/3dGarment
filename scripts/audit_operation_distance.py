"""Measure reference-assisted distances to complete commands on novel graphs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_balanced_reach import STAGES, merge
from audit_ordered_amounts import inventory
from audit_ordered_instructions import annotated, rings
from audit_sewn_order import levels
from boundary_bundles import train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_components import ARMS, collect, footprint
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from operation_distance import POLICIES, distances
from plan_conditional_links import private
from plan_typed_links import attach
from predict_bundle_axis import addresses
from predict_interval_neighbors import assemble, infer, load_models
from predict_port_rank import FROZEN
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_interval_neighbors import slices
from train_pair_readout import backbone
from train_typed_links import Slots, pool

from sewable.gen.stitch_program import compact

SPEC = Path("docs/operation-distance.md")
READERS = ("original", "joint", "role", "matched", "median", "uniform", "shift")


def evaluate(
    r,
    previous,
    audited,
    base_codes,
    chosen,
    dec,
    ports,
    donors,
    model,
    raw,
    merged,
    target,
    ring,
    options,
    reader,
):
    start = dec.offsets[:-1] + r["plans"][0]["picks"]
    parts, _, _ = collect(start, donors, dec, ports)
    fine, broad = dec.costs(merged)
    limits = dec.A[len(dec.keys) : dec.start].toarray()
    low, high = dec.lo[len(dec.keys) : dec.start], dec.hi[len(dec.keys) : dec.start]

    def apply(e):
        ids = start.copy()
        if e:
            g, j = np.array(e).T
            ids[g] = j
        return ids

    def valid(ids):
        total = limits[:, ids].sum(1)
        return np.all(total >= low) and np.all(total <= high)

    local = []
    for e in sorted(parts):
        ids = apply(e)
        if not np.array_equal(dec.codes[ids], dec.codes[start]) and valid(ids):
            local.append(e)
    if len(local) != r["stats"]["local_ok"]:
        raise ValueError("Changed single-switch count")
    menu = {
        tuple(map(tuple, r["records"][j].get("diff", []))): j for j in r["menus"]["sum"]
    }
    if not set(menu) <= {(), *local}:
        raise ValueError("Original menu lost")
    distinct = set(local)
    counts = {"base": 1, "four": len(menu), "single": len(local) + 1}
    omitted = 0
    for e in merge(local):
        if valid(apply(e)):
            distinct.add(e)
        else:
            omitted += 1
    counts["double"] = 1 + len(distinct)
    if counts != previous["counts"] or omitted != previous["omitted"]:
        raise ValueError("Different proposal counts")
    best = {k: {} for k in STAGES}
    local = set(local)

    def test(e):
        ids = apply(e)
        c = dec.classes[ids]
        if e and (c[dec.panels].sum(), c[~dec.panels].sum()) != tuple(map(len, target)):
            return
        v = attach(dec, dec.unpack(ids, fine, broad), model["bank"], raw)
        data = shape(v["actions"])
        oriented = levels(data, target)["oriented"]
        if e and not oriented:
            return
        plan = {**v, "operations": v[reader]}
        codes = assemble(plan, addresses(plan, model), None, chosen, options, model)
        if not e and any(codes[k] != base_codes[k] for k in READERS):
            raise ValueError("Changed interval commands")
        if not oriented:
            return
        d = distances(data, addresses(plan, model), codes, ring, model, options)
        if d is None:
            return
        for stage, ok in zip(
            STAGES, (not e, e in menu, not e or e in local, True), strict=True
        ):
            if ok:
                for k, obj in d.items():
                    entry = best[stage].setdefault(k, {})
                    for f, p in obj.items():
                        if f not in entry or (p[f], p["role"]) < (
                            entry[f][f],
                            entry[f]["role"],
                        ):
                            entry[f] = {**p, "diff": [list(x) for x in e]}

    test(())
    for e in sorted(distinct, key=lambda e: (e not in local, e)):
        test(e)
    for stage in STAGES:
        if bool(best[stage]) != ("feasible" in previous["winners"][stage]):
            raise ValueError("Changed feasible program count")
        for k in READERS:
            zero = bool(best[stage]) and best[stage][k]["full"]["full"] == 0
            if zero != (audited["best"][stage][k] == 4):
                raise ValueError("Zero distance mismatch")
    return {
        "best": best,
        "order": {s: int("oriented" in previous["winners"][s]) for s in STAGES},
    }


def tables(rows):
    out = []
    for arm in (*ARMS, "union"):
        use = ARMS if arm == "union" else (arm,)
        for stage in STAGES:
            for reader in (*POLICIES, "any"):
                policies = READERS if reader == "any" else (reader,)
                count = {
                    "order": 0,
                    "feasible": 0,
                    "zero": 0,
                    "one": 0,
                    "two": 0,
                    "three": 0,
                    "four_plus": 0,
                    "role_zero": 0,
                    "role_one": 0,
                    "role_many": 0,
                    "edits": 0,
                    "role_edits": 0,
                    "kind": 0,
                    "direction": 0,
                    "amount": 0,
                }
                for row in rows:
                    count["order"] += int(
                        any(row["arms"][a]["order"][stage] for a in use)
                    )
                    candidates = [
                        row["arms"][a]["best"][stage][k]
                        for a in use
                        if row["arms"][a]["best"][stage]
                        for k in policies
                    ]
                    if not candidates:
                        continue
                    count["feasible"] += 1
                    r = min(t["role"]["role"] for t in candidates)
                    z = min(
                        (t["full"] for t in candidates),
                        key=lambda q: (q["full"], q["role"]),
                    )
                    count[("role_zero", "role_one", "role_many")[min(2, r)]] += 1
                    count[
                        ("zero", "one", "two", "three", "four_plus")[min(4, z["full"])]
                    ] += 1
                    count["edits"] += z["full"]
                    count["role_edits"] += z["role"]
                    for _, _, q, _ in z["changes"]:
                        count[("kind", "direction", "amount")[q - 1]] += 1
                out.append(
                    dict(arm=arm, stage=stage, reader=reader, n=len(rows), **count)
                )
    return out


@torch.no_grad()
def run(features, data, serial, plain, paired, root, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, q, cfg = backbone(features, data, serial, plain, "val")
    draw = root / "port_components"
    grade = root / "port_component_grade"
    a, idx = inputs(draw, "all", "draw_port_components")
    b, files = inputs(grade, "all", "grade_port_components")
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if (
        not digest(draw / "all/done.json") == FROZEN == b["origin"][0]
        or digest(refs) != b["refs"]
        or not a["paired"] == b["paired"] == cfg["paired"]
        or a["fit"] != digest(fit / "done.json")
    ):
        raise ValueError("Different proposals")
    keys, vocab, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([keys, vocab]) != compact([m["keys"], m["vocab"]]):
        raise ValueError("Changed dictionary")
    dec = Search(keys, vocab)
    ports = footprint(dec)
    opts = inventory(m, load_fit(root, data, cfg))
    scores = {}
    for arm in ARMS:
        net = Slots(q.size(1), [range(v) for v in m["width"]])
        p = fit / (arm + ".pt")
        if digest(p) != m["fits"][arm]["hash"]:
            raise ValueError("Changed classifier")
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(q[:112]), net.net(q[112:])])
        scores[arm] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(m["bank"])).numpy(),
        )
    truth = cohort(paired, refs)
    novel = [i for i in range(1, 501) if checked(grade, files, i)["novel"]]
    if len(novel) != 42:
        raise ValueError("Different novel set")
    archive = root / "port_reach"
    old, checks = inputs(archive, "all", "audit_balanced_reach")
    predictions = root / "interval_predictions"
    blind, commands = inputs(predictions, "all", "predict_interval_neighbors")
    _, x, train = backbone(features, data, serial, plain, "train")
    t, emb, fits = load_models(root, data, train, x, q, m)
    if (
        old["origin"] != digest(grade / "all/done.json")
        or fits != blind["fits"]
        or blind["paired"] != cfg["paired"]
    ):
        raise ValueError("Different reference archive")
    history_dir = root / "switch_readers"
    former, archive_files = inputs(history_dir, "all", "audit_switch_readers")
    if former["orders"] != digest(archive / "all/done.json") or former[
        "predictions"
    ] != digest(predictions / "all/done.json"):
        raise ValueError("Mismatched archives")
    out = root / "operation_distance"
    out.mkdir(exist_ok=True)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "operation_distance",
                "audit_switch_readers",
                "audit_ordered_bundles",
                "audit_balanced_reach",
                "predict_interval_neighbors",
                "predict_bundle_axis",
                "train_interval_neighbors",
                "draw_port_components",
                "grade_port_components",
                "train_typed_links",
                "score_coupled_images",
                "audit_ordered_amounts",
                "audit_ordered_instructions",
                "fit_bundle_axis",
                "plan_typed_links",
                "boundary_bundles",
                "audit_sewn_order",
                "score_anonymous_beam",
                "stitch_topology",
                "direct_gather_mode",
            )
        ),
        "spec": digest(SPEC),
        "readers": digest(history_dir / "all/done.json"),
        "orders": digest(archive / "all/done.json"),
        "predictions": digest(predictions / "all/done.json"),
        "origin": digest(grade / "all/done.json"),
        "axis": digest(root / "axis_fit/full.json"),
    }
    record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    saved = {}
    ranks = novel[:4] if first else novel
    chosen = {i: {} for i in ranks}
    for h, obs in slices(t):
        for pos in range(0, len(ranks), 32):
            sub = ranks[pos : pos + 32]
            answers = infer(h, obs, np.array(sub) - 1, emb, m, opts)
            for i, res in zip(sub, answers, strict=True):
                chosen[i][h] = res
    for i in ranks:
        name = f"case_{i:03d}.json"
        v = checked(draw, idx, i)
        g = checked(grade, files, i)
        if g["input"][0] != idx[name]:
            raise ValueError("Lost rank")
        ref = truth[i - 1]
        target = structure(json.loads(ref["geometry_text"]))
        ring = rings(annotated(target, truth=expected(*reference(ref))), True)
        donors = y.numpy()[v["neighbors"]]
        prev = checked(archive, checks, i)
        saved_readers = checked(history_dir, archive_files, i)
        base = checked(predictions, commands, i)
        if prev["input"] != files[name] or base["input"]["typed_draw"] != v["input"]:
            raise ValueError("Mismatched input")
        arms = {
            k: evaluate(
                v["runs"][k],
                prev["arms"][k],
                saved_readers["arms"][k],
                base["runs"][k + "_1212"],
                chosen[i],
                dec,
                ports,
                donors,
                m,
                u[i - 1],
                w[i - 1],
                target,
                ring,
                opts,
                "mode" if k == "marginal" else "operations",
            )
            for k, (u, w) in scores.items()
        }
        row = {
            "rank": i,
            "input": files[name],
            "source": digest(out / "protocol.json"),
            "arms": arms,
        }
        if pilot and i in novel[:4] and row != checked(out, pilot, i):
            raise ValueError("Pilot mismatch")
        if not published:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    name = "opdistance_scores.csv"
    part = "first" if first else "all"
    t = tables(rows)
    if not published:
        finish(out, part, saved, {name: t})
    _, history = inputs(out, part, Path(__file__).stem)
    if any(checked(out, history, r["rank"]) != r for r in rows):
        raise ValueError("Changed witnesses")
    path = out / part / name
    if (
        render(t) != path.read_bytes()
        or published
        and path.read_bytes() != Path("reports", name).read_bytes()
    ):
        raise ValueError("Changed table")
    print(name, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
