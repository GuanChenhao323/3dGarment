"""Condition anonymous procedural amount estimates on the frozen predicted role."""

import argparse
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
from action_lookup import addresses
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from read_bundle_roles import emit, flip
from seam_fragments import signature

from sewable.gen.stitch_program import compact

MODES = ("majority", "unanimous", "median", "global")


def fit(data, paired, small=False):
    meta = read(data / "protocol.json")
    if not (
        meta["paired"] == paired
        and not meta["pilot"]
        and all(
            digest(data / k) == meta["files"][k] for k in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Training split drift")
    labels = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        steps = z["steps"][:, 0]
        idx = z["offsets"]
    if (
        len(idx) != 10001
        or idx[0]
        or idx[-1] != len(labels)
        or len(labels) != len(steps)
    ):
        raise ValueError("Incomplete training")
    full, local, global_values = defaultdict(list), defaultdict(list), defaultdict(list)
    n = 0
    for a, b in pairwise(idx[:129] if small else idx):
        key, _, slots = addresses(steps[a:b].tolist())
        for pos, side, ctx in slots:
            k, x = labels[a + pos]
            if int(k) != k or not np.isfinite(x):
                raise ValueError("Damaged label")
            n += 1
            if not k:
                continue
            role = flip(int(k), side)
            full[key, pos, role].append(float(x))
            local[ctx, role].append(float(x))
            global_values[int(k) > 2].append(float(x))
    print("training", n, len(full), len(local), flush=True)
    return full, local, {k: median(v) for k, v in global_values.items()}


def choices(command, side, full, local, globals_):
    if not command:
        return dict.fromkeys(MODES, 0), None
    kind, donor, _ = command
    role = flip({"ease": 1, "gather": 3}[kind] + donor, side)
    values = full if len(full) >= 2 else local
    result = dict.fromkeys(MODES, command)
    result["global"] = emit((role, globals_[kind == "gather"]), side)
    src = "sparse"
    if len(values) >= 2:
        value, count = Counter(values).most_common(1)[0]
        result["median"] = emit((role, median(values)), side)
        src = "mixed"
        if count * 2 > len(values):
            result["majority"] = emit((role, value), side)
            src = "majority"
        if count == len(values):
            result["unanimous"] = result["majority"]
            src = "unanimous"
    if any(k[:2] != command[:2] for k in result.values()):
        raise ValueError("Changed role")
    return result, src


def propose(net, actions, entry):
    full, local, globals_ = net
    key, stitches, slots = addresses(actions)
    if compact(stitches) != compact(entry["drawing"]["geometry"]["stitches"]):
        raise ValueError("Wrong stitch order")
    values = {k: [] for k in MODES}
    counts = Counter()
    evidence = []
    for command, (pos, side, ctx) in zip(
        entry["codes"]["predicted"], slots, strict=True
    ):
        role = (
            0
            if not command
            else flip((1 if command[0] == "ease" else 3) + command[1], side)
        )
        f = full.get((key, pos, role), [])
        l = local.get((ctx, role), [])
        outputs, src = choices(command, side, f, l, globals_)
        if src:
            counts[src] += 1
        evidence.append([src, len(f), len(l)])
        for k in MODES:
            values[k].append(outputs[k])
    return values, evidence, counts


def run(data, root, out, first):
    dm, df = inputs(root / "draw", "all", "draw_boundary_bundles")
    bm, bf = inputs(root / "blind", "all", "decode_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["decoded"] == digest(root / "blind/protocol.json")
        and read(root / "fit/protocol.json")["data"] == digest(data / "protocol.json")
        and bm["fit"] == digest(root / "fit/all/done.json")
    ):
        raise ValueError("Different generator")
    if first:
        fit(data, dm["paired"], True)
    model = fit(data, dm["paired"])
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "read_bundle_roles",
                    "action_lookup",
                    "anonymous_pattern",
                    "panel_interfaces",
                    "draw_port_stream",
                )
            ),
            "data": digest(data / "protocol.json"),
            "paired": dm["paired"],
            "draw": digest(root / "draw/all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "pin_bundle_amounts")[1]
    files = {}
    totals = Counter()
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d = checked(root / "draw", df, i)
        b = checked(root / "blind", bf, i)
        if d["input"] != bf[name]:
            raise ValueError("Input drift")
        entry = d["entries"][d["owners"]["joint"]]
        if entry["drawing"]["status"] != "ok":
            raise ValueError("Frozen drawing missing")
        values, evidence, counts = propose(model, b["plans"]["joint"]["actions"], entry)
        totals.update(counts)
        row = {
            "rank": i,
            "source": stamp,
            "draw": df[name],
            "codes": values,
            "evidence": evidence,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
    print("support", totals, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
