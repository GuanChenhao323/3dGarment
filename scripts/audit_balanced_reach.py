"""Reference-assisted coverage of one and two disjoint balanced switches."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from audit_ordered_amounts import inventory, solve
from audit_ordered_instructions import annotated, rings
from audit_sewn_order import levels
from boundary_bundles import train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_components import ARMS, collect, footprint
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from plan_conditional_links import private
from plan_typed_links import attach
from predict_port_rank import FROZEN
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone
from train_typed_links import Slots, pool

from sewable.gen.stitch_program import compact

SPEC = Path("docs/port-reach.md")
MEASURES = (
    "both",
    "incidence",
    "oriented",
    "exact",
    "role",
    "emitted",
    "reassigned",
    "adjusted",
    "feasible",
)
STAGES = ("base", "four", "single", "double")


def merge(edits):
    groups = [{g for g, _ in e} for e in edits]
    for a, b in combinations(range(len(edits)), 2):
        if groups[a].isdisjoint(groups[b]):
            yield tuple(sorted(edits[a] + edits[b]))


def evaluate(
    r, prior, dec, ports, donors, model, raw, merged, target, ring, options, reader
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
    winners = {k: {} for k in STAGES}
    local = set(local)

    def record(e, score):
        for k, allow in zip(
            STAGES, (not e, e in menu, not e or e in local, True), strict=True
        ):
            if allow:
                for f in MEASURES:
                    if score[f] and f not in winners[k]:
                        winners[k][f] = [list(item) for item in e]

    true_counts = tuple(map(len, target))

    def test(e):
        ids = apply(e)
        c = dec.classes[ids]
        if (c[dec.panels].sum(), c[~dec.panels].sum()) != true_counts:
            if e in menu and prior["details"][menu[e]]["both"]:
                raise ValueError("Lost counts")
            return
        plan = attach(dec, dec.unpack(ids, fine, broad), model["bank"], raw)
        if e in menu and any(
            plan[k] != r["plans"][menu[e]][k]
            for k in ("actions", "mode", "operations", "slots")
        ):
            raise ValueError("Changed base or menu drawing")
        z = levels(shape(plan["actions"]), target)
        a, b = solve(plan, reader, ring, options, model) if z["oriented"] else (0, 0)
        if not z["both"] or a > b:
            raise ValueError("Invalid coverage")
        record(
            e,
            {
                **z,
                "role": a >= 3,
                "emitted": a == 7,
                "adjusted": a >= 6,
                "reassigned": b == 7,
                "feasible": b >= 6,
            },
        )

    test(())
    for e in sorted(distinct, key=lambda e: (e not in local, e)):
        test(e)
    for k, old in (("base", "base"), ("four", "pool_sum")):
        if any(
            int(new in winners[k]) != prior["scores"][old][f]
            for new, f in (
                ("both", "both"),
                ("incidence", "incidence"),
                ("oriented", "oriented"),
                ("exact", "exact"),
                ("emitted", "ordered"),
            )
        ):
            raise ValueError("Changed proposal verification")
    return {"winners": winners, "counts": counts, "omitted": omitted}


def tables(rows):
    t = []
    for a in (*ARMS, "union"):
        use = ARMS if a == "union" else (a,)
        for k in STAGES:
            props = sum(r["arms"][arm]["counts"][k] for r in rows for arm in use)
            score = {
                f: sum(
                    any(f in r["arms"][arm]["winners"][k] for arm in use) for r in rows
                )
                for f in MEASURES
            }
            t.append(dict(arm=a, stage=k, n=len(rows), proposals=props, **score))
    return t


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
    out = root / "port_reach"
    out.mkdir(exist_ok=True)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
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
        "origin": digest(grade / "all/done.json"),
        "axis": digest(root / "axis_fit/full.json"),
    }
    record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    saved = {}
    for i in novel[:4] if first else novel:
        name = f"case_{i:03d}.json"
        v = checked(draw, idx, i)
        g = checked(grade, files, i)
        if g["input"][0] != idx[name]:
            raise ValueError("Lost rank")
        ref = truth[i - 1]
        target = structure(json.loads(ref["geometry_text"]))
        ring = rings(annotated(target, truth=expected(*reference(ref))), True)
        donors = y.numpy()[v["neighbors"]]
        arms = {
            k: evaluate(
                v["runs"][k],
                g["results"][k],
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
    name = "portreach_scores.csv"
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
