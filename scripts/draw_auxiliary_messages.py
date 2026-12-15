"""Independently redraw with constant messages during training or only at inference."""

import argparse
from pathlib import Path

import torch
from audit_boundary_bundles import restore
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_edge_messages import generate
from draw_port_stream import checked
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_auxiliary_messages import model
from train_edge_messages import load, slots
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand

ARMS = ("auxiliary", "muted")
POLICIES = ("equal", "auxiliary", "program")


def redraw(i, x, program, aux, seq, names, lookup, old):
    # The shared generator's plain slot passes plain=True and its measured
    # slot serializes the second learned reader. The public arm names below
    # identify the actual networks, independently of those call positions.
    calls = {"plain": program, "measured": aux, "program": program}
    drawings, rules = generate(
        i, x, calls, seq, names, lookup, old["codes"]["anonymous"]
    )
    if (
        drawings["program"] != old["drawings"]["program"]
        or rules["program"] != old["codes"]["program"]
    ):
        raise ValueError("Procedural replay changed")
    d = {"muted": drawings["plain"], "auxiliary": drawings["measured"]}
    if not any(rules["program"]) and d["muted"] != drawings["program"]:
        raise ValueError("An equality message changed geometry")
    codes = {
        "equal": rules["equal"],
        "program": rules["program"],
        "auxiliary": rules["measured"],
    }
    return d, codes


def self_check(d, codes):
    # A response diagnostic, never used as independent verification.
    if d["status"] != "ok":
        return None
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    result = []
    for op in expand(obj, codes):
        v = residual(p, op)
        result.append([op[0], round(v * 1000), int(v <= 3)])
    return result


def response(old, drawings, codes):
    active = old["drawings"]["program"]
    muted = drawings["muted"]
    return {
        k: self_check(d, codes["program"])
        for k, d in (("program", active), ("muted", muted))
    }


@torch.no_grad()
def run(features, data, serial, plain, root, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    _, x, cfg = backbone(features, data, serial, plain, "val")
    bm, bf = inputs(root / "blind", "all", "decode_boundary_bundles")
    dm, df = inputs(root / "messages_draw", part, "draw_edge_messages")
    fit = root / "fit"
    meta = read(fit / "all/done.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and len(x) == 500
        and not dm["smoke"]
        and bm["fit"] == digest(fit / "all/done.json")
        and bm["paired"] == dm["paired"] == cfg["paired"]
        and dm["trained"] == digest(root / "messages/all/done.json")
        and dm["blind"] == digest(root / "blind/all/done.json")
    ):
        raise ValueError("Wrong drawing inputs")
    program = load(root / "messages", fit, cfg, data, plain, x)["program"]
    aux = model(root, cfg, data, plain, x, root / "auxiliary", False)
    lookup = slots(fit)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_boundary_bundles",
                    "draw_edge_messages",
                    "draw_port_stream",
                    "predict_receiver",
                    "train_edge_messages",
                    "train_auxiliary_messages",
                    "train_pair_readout",
                    "score_stitch_program",
                    "repair_rectangular_panels",
                    "solve_local_seam_graph",
                    "free_pair_readout",
                )
            ),
            "paired": dm["paired"],
            "draw": digest(root / "messages_draw/protocol.json"),
            "trained": digest(root / "auxiliary/all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_auxiliary_messages")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        b = checked(root / "blind", bf, i)
        old = checked(root / "messages_draw", df, i)
        if old["blind"] != bf[k]:
            raise ValueError("Changed plan")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != df[k]:
                raise ValueError("Pilot drift")
        else:
            path = b["plans"]["joint"]
            masks, _ = restore(meta, path, False)
            d, codes = redraw(
                i,
                x[i - 1 : i],
                program,
                aux,
                path["actions"],
                sorted(k[0] for k in masks),
                lookup,
                old,
            )
            solutions = {}
            same = d["muted"] == old["drawings"]["program"]
            for a in ARMS:
                if d[a]["status"] != "ok":
                    continue
                if a == "muted" and same:
                    solutions[a] = {
                        m: old["solutions"]["program"][m]
                        if m != "auxiliary"
                        else solve(d[a], {m: codes[m]})[m]
                        for m in POLICIES
                    }
                else:
                    solutions[a] = solve(d[a], codes)
                if set(solutions[a]) != set(POLICIES):
                    raise ValueError("Incomplete projection")
            row = {
                "rank": i,
                "source": stamp,
                "input": df[k],
                "drawings": d,
                "codes": codes,
                "solutions": solutions,
                "identical": int(same),
                "response": response(old, d, codes),
            }
            record_json(out / k, row)
        files[k] = digest(out / k)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
