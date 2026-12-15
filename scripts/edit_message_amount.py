"""Change only the first predicted gather amount seen by the neural drawing head."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, decode_rule, draw
from audit_boundary_bundles import restore
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import displacement
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_edge_messages import graph, load, pack, slots
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand

STEP = math.log(1.05)


def intervene(message, j, codes):
    n = len(codes)
    if not 0 <= j < n or message.shape != (2 * n, 6):
        raise ValueError("Bad index")
    kind, side, ratio = codes[j]
    if kind != "gather" or sorted([side, 1 - side]) != [0, 1]:
        raise ValueError("Wrong relation")
    q = message.clone()
    for at, c in ((j, 3 + side), (j + n, 4 - side)):
        if (
            q[at, :5].argmax().item() != c
            or abs(q[at, 5].item() - math.log(ratio)) > 1e-6
        ):
            raise ValueError("Wrong side or value")
        q[at, 5] += STEP
    return q


def redraw(net, x, batch, seq, codes, j=None):
    calls = []

    def replace(mod, args):
        if calls:
            raise ValueError("Repeated input")
        calls.append(1)
        return (intervene(args[0], j, codes),)

    handle = net.read.register_forward_pre_hook(replace) if j is not None else None
    try:
        shape, scores = net(x, batch)
    finally:
        if handle is not None:
            handle.remove()
    if (j is not None and not calls) or [
        decode_rule(z) for z in scores.tolist()
    ] != codes:
        raise ValueError("Rule prediction changed")
    ix = batch[0][:, 7].numpy()
    values = np.zeros((len(seq), len(SCALE)))
    kinds = np.full(len(seq), -1)
    values[ix] = np.sinh(shape[:, 4:].double().numpy()) * SCALE
    kinds[ix] = shape[:, :4].argmax(1).numpy()
    obj, order = draw(seq, kinds, values)
    if order != batch[1][:, 2].tolist():
        raise ValueError("Lost operand order")
    return obj


def lengths(p, op):
    a, b = [float(p.edge(tuple(k)).length()) for k in op[1:3]]
    if not 0 < min(a, b) or not math.isfinite(a + b):
        raise ValueError("Invalid arc length")
    return [a, b]


def measure(p, q, ops, j, after):
    before = ops[j]
    x, y = lengths(p, before), lengths(q, after)
    delta = math.log(y[0] / y[1]) - math.log(x[0] / x[1])
    pre = residual(p, before)
    unchanged = residual(p, after)
    post = residual(q, after)
    count = sum(
        residual(p, t) <= 3 < residual(q, t) for k, t in enumerate(ops) if k != j
    )
    return {
        "lengths": [x, y],
        "response": delta / STEP,
        "up": int(delta > math.log1p(0.0001)),
        "down": int(delta < math.log1p(-0.0001)),
        "half": int(delta >= STEP / 2),
        "valid_before": int(pre <= 3),
        "hold_pass": int(unchanged <= 3),
        "new_pass": int(post <= 3),
        "gain": int(unchanged > 3 >= post),
        "loss": int(unchanged <= 3 < post),
        "harmed": count,
        "fresh": int(pre <= 3 and unchanged > 3),
        "recovered": int(pre <= 3 and unchanged > 3 >= post),
        "motion_um": round(1000 * displacement(p, q)),
        "residual_mm": [pre, unchanged, post],
    }


def inspect(net, x, batch, seq, old):
    d = old["drawings"]["program"]
    codes = old["codes"]["program"]
    obj = redraw(net, x, batch, seq, codes)
    if obj != d["geometry"]:
        raise ValueError("Non-identical source")
    if d["status"] != "ok":
        return {"status": "rejected"}
    j = next((k for k, c in enumerate(codes) if c and c[0] == "gather"), None)
    if j is None:
        return {"status": "absent"}
    other = redraw(net, x, batch, seq, codes, j)
    if other["stitches"] != obj["stitches"]:
        raise ValueError("Connectivity changed")
    ops = expand(obj, codes)
    after = [*ops[j][:3], ops[j][3] * 1.05]
    record = {"index": j, "target": after, "edited": other}
    p = parse_output(compact(obj), "geometry")[0]
    try:
        q = parse_output(compact(other), "geometry")[0]
        lengths(p, after)
        lengths(q, after)
    except ERRORS as e:
        return dict(status="invalid", reason=str(e), **record)

    def types(o):
        return [e[0] for t in o["panels"] for e in t["edges"]]

    result = measure(p, q, ops, j, after)
    result["curve_change"] = int(types(obj) != types(other))
    return dict(status="ok", stats=result, **record)


def tables(rows):
    out = []
    for scope in ("all", "unseen", "new_graph"):
        group = [r for r in rows if scope in r["tags"]]
        if not group:
            continue
        v = [r["stats"] for r in group if r["status"] == "ok"]
        counts = {
            s: sum(r["status"] == s for r in group)
            for s in ("ok", "absent", "invalid", "rejected")
        }
        if sum(counts.values()) != len(group):
            raise ValueError("Lost status")
        fields = (
            "up",
            "down",
            "half",
            "valid_before",
            "hold_pass",
            "new_pass",
            "gain",
            "loss",
            "fresh",
            "recovered",
            "harmed",
            "curve_change",
        )
        a = {k: sum(m[k] for m in v) for k in fields}
        for t, scale in (("response", 1e6), ("motion_um", 1)):
            a[t + "_median" + ("_ppm" if t == "response" else "")] = (
                round(scale * np.median([m[t] for m in v])) if v else ""
            )
        out.append(dict(support=scope, n=len(group), **counts, **a))
    return {"scores.csv": out}


@torch.no_grad()
def run(features, data, serial, plain, root, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    _, x, cfg = backbone(features, data, serial, plain, "val")
    dm, df = inputs(root / "messages_draw", part, "draw_edge_messages")
    bm, bf = inputs(root / "blind", "all", "decode_boundary_bundles")
    gm, gf = inputs(root / "grade", "all", "grade_boundary_bundles")
    fit = root / "fit"
    planner = read(fit / "all/done.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and len(x) == 500
        and dm["paired"] == cfg["paired"] == bm["paired"]
        and bm["fit"] == digest(fit / "all/done.json")
        and dm["blind"] == digest(root / "blind/all/done.json")
        and gm["decoded"] == digest(root / "blind/protocol.json")
        and not dm["smoke"]
        and dm["trained"] == digest(root / "messages/all/done.json")
    ):
        raise ValueError("Mixed experiment")
    net = load(root / "messages", fit, cfg, data, plain, x)["program"]
    lookup = slots(fit)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "anonymous_pattern",
                    "audit_boundary_bundles",
                    "train_edge_messages",
                    "train_pair_readout",
                    "score_coupled_images",
                    "score_stitch_program",
                    "draw_port_stream",
                    "repair_rectangular_panels",
                    "solve_local_seam_graph",
                    "stitch_topology",
                )
            ),
            "draw": digest(root / "messages_draw/protocol.json"),
            "grade": digest(root / "grade/all/done.json"),
            "step": STEP,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "edit_message_amount")[1]
    files = {}
    rows = []
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        b = checked(root / "blind", bf, i)
        d = checked(root / "messages_draw", df, i)
        path = b["plans"]["joint"]
        masks, _ = restore(planner, path, False)
        seq = path["actions"]
        batch = pack([graph(seq, sorted(k[0] for k in masks), lookup)])
        result = inspect(net, x[i - 1 : i], batch, seq, d)
        g = checked(root / "grade", gf, i)
        if d["blind"] != bf[k] or g["input"] != bf[k]:
            raise ValueError("Changed image")
        row = dict(rank=i, source=stamp, input=df[k], tags=g["tags"], **result)
        if pilot and i <= 120 and row != checked(out, pilot, i):
            raise ValueError("Changed pilot")
        record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
