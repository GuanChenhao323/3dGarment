"""Choose factors on all restored predicted sites before seeing any references."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen, solve_once
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from draw_protected_gathers import checks
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_material_choice import rules
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

ARMS = ("rmode", "pmode")


def replace(declared, restored, protected, fixed):
    r, p = list(restored), list(protected)
    positions = []
    for i, (prior, med, both, choice) in enumerate(
        zip(declared, restored, protected, fixed, strict=True)
    ):
        if prior == med:
            continue
        if prior or not med or both != med or not choice or choice[:2] != med[:2]:
            raise ValueError("Changed role")
        positions.append(i)
        r[i] = p[i] = choice
    return {"rmode": r, "pmode": p}, positions


def commands_for(old, base, safe, count):
    free, prior = checks(old, base)
    entries = {**old["entries"], **safe["entries"]}
    owners = {**old["owners"], **safe["owners"]}
    if any(entries[owners[k]]["rules"] != command for k, command in prior.items()):
        raise ValueError("Prior decision changed")
    fixed = rules(torch.tensor(count["actions"]["fixed"]))
    commands, sites = replace(
        entries[owners["declared"]]["rules"], prior["restore"], prior["protect"], fixed
    )
    return free, commands, sites, entries, owners


def generate(ctx, actions, old, base, safe, count, i):
    net, x, cls, rec, original = ctx
    free, commands, sites, existing_entries, old_owners = commands_for(
        old, base, safe, count
    )
    existing = {compact(e["rules"]): k for k, e in existing_entries.items()}
    owners = {}
    pending = {}
    for k in ARMS:
        key = compact(commands[k])
        if key not in existing:
            existing[key] = k
            pending[k] = commands[k]
        owners[k] = existing[key]
    pilot = i in PILOT
    entries = {}
    if pending or pilot:
        img = x[i - 1 : i]
        draft = render_choice(net, img, cls, rec, actions, i, 1.1)["drawing"]
        control = existing_entries[old_owners["restore"]]
        if pilot:
            pending = {"restore": control["rules"], **pending}
        for k, request in pending.items():
            result = proposals(net, img, actions, original, cls, draft, request)
            if json.loads(compact(result["free"])) != free:
                raise ValueError("Different initial proposal")
            closed = result["late"]
            d = closed["drawing"]
            check_frozen(d, old["entries"]["free"]["closed"]["drawing"])
            value = {
                "rules": request,
                "closed": closed,
                "solution": solve_once(d, request),
            }
            if k == "restore":
                if json.loads(compact(value)) != control:
                    raise ValueError("Baseline changed")
            else:
                entries[k] = value
    return {"entries": entries, "owners": owners, "sites": sites}


@torch.no_grad()
def run(
    features, data, serial, plain, relations, receiver, base, root, first, published
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(receiver, cfg, plain, relations, False)
    cls = heads(relations, plain, cfg)
    original, small = load(base, cfg, plain, relations, receiver)

    p, pf = inputs(root / "plans", "all", "plan_conditional_links")
    b, bf = inputs(root / "draw", "all", "draw_conditional_links")
    if (
        short
        or small
        or p["paired"] != cfg["paired"]
        or b["weights"][:4]
        != [digest(k / "done.json") for k in (plain, relations, receiver, base)]
        or b["plans"] != digest(root / "plans/all/done.json")
    ):
        raise ValueError("Wrong planner or head")
    m, mf = inputs(root / "material_draw", "all", "draw_material_choice")
    if (
        m["origin"] != digest(root / "draw/all/done.json")
        or m["paired"] != cfg["paired"]
    ):
        raise ValueError("Wrong proposal")
    prior, zf = inputs(root / "protected_draw", "all", "draw_protected_gathers")
    count, cf = inputs(root / "count_draw", "all", "gather_cardinality")
    origin = digest(root / "material_draw/all/done.json")
    if prior["origin"] != origin or count["origins"]["material_draw"] != origin:
        raise ValueError("Different model")
    out = root / "conditional_restore_draw"
    info = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/conditional-restoration.md")),
        "helpers": {
            **prior["helpers"],
            **count["helpers"],
            **signature(("draw_protected_gathers", "gather_cardinality")),
        },
        "origins": {
            k: digest(root / k / "all/done.json")
            for k in ("protected_draw", "count_draw", "material_draw")
        },
        "paired": cfg["paired"],
    }
    if published:
        meta, archive = inputs(out, "all", "conditional_restoration")
        if meta != info:
            raise ValueError("Source drift")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    saved = {}
    ctx = net, x, cls, recv["independent"], original
    fresh = 0
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        old = checked(root / "material_draw", mf, i)
        base = checked(root / "draw", bf, i)
        if old["input"] != bf[name] or base["input"] != pf[name]:
            raise ValueError("Unpaired data")
        actions = checked(root / "plans", pf, i)["plans"]["joint"]["actions"]
        safe = checked(root / "protected_draw", zf, i)
        fixed = checked(root / "count_draw", cf, i)
        if safe["input"] != mf[name] or fixed["input"]["material_draw"] != mf[name]:
            raise ValueError("Unpaired choices")
        result = generate(ctx, actions, old, base, safe, fixed, i)
        fresh += len(result["entries"])
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": stamp,
                    "input": [mf[name], zf[name], cf[name]],
                    **result,
                }
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Drawing drift")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 100 == 0:
            print("sealed", i, flush=True)
    part = "first" if first else "all"
    if not published:
        finish(out, part, saved)
    if sealed(out, part) != saved:
        raise ValueError("Wrong manifest")
    print("new projections", fresh, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "base",
        "root",
    ):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
