"""Apply role protection using frozen predictions only and seal changed constructions."""

import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen, solve_once
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from grade_material_choice import validate
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

NEW = ("restore", "protect")


def choose(mass, declared, median):
    choices = {k: [] for k in NEW}
    for p, d, m in zip(mass, declared, median, strict=True):
        if not 0 <= p <= 1.000001 or (p >= 0.90 and not m) or (p <= 0.10 and m):
            raise ValueError("Inconsistent confidence")
        restore = m if p >= 0.90 and not d else d
        choices["restore"].append(restore)
        choices["protect"].append(0 if p <= 0.10 else restore)
    return choices


def checks(raw, base):
    free, arms = validate(raw, base)
    saved = raw["probability"]["declared"]
    binary = zlib.decompress(base64.b64decode(saved["f32le"], validate=True))
    dist = np.frombuffer(binary, dtype="<f4").reshape(saved["shape"])
    mass = dist[:, 1:].sum(1, dtype=np.float64)
    return free, choose(mass, arms["declared"], arms["median"])


def generate(ctx, actions, old, base, i):
    net, x, cls, rec, original = ctx
    free, commands = checks(old, base)
    existing = {compact(v["rules"]): k for k, v in old["entries"].items()}
    owners = {}
    pending = {}
    for k in NEW:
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
        control = old["entries"][old["owners"]["declared"]]
        if pilot:
            pending = {"declared": control["rules"], **pending}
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
            if k == "declared":
                if json.loads(compact(value)) != control:
                    raise ValueError("Baseline changed")
            else:
                entries[k] = value
    return {"entries": entries, "owners": owners}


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
    out = root / "protected_draw"
    info = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/protect-gathers.md")),
        "helpers": {
            **m["helpers"],
            **signature(("grade_material_choice", "draw_material_choice")),
        },
        "origin": digest(root / "material_draw/all/done.json"),
        "paired": cfg["paired"],
    }
    if published:
        meta, archive = inputs(out, "all", "draw_protected_gathers")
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
        result = generate(ctx, actions, old, base, i)
        fresh += len(result["entries"])
        row = json.loads(
            compact({"rank": i, "source": stamp, "input": mf[name], **result})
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
