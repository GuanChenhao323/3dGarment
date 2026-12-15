"""Five-role instruction tables on anonymous streams and generated panel-pair options."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
from action_lookup import addresses, code, vote
from anonymous_pattern import name
from audit_boundary_bundles import restore
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def flip(role, side):
    if role not in range(5) or side not in (0, 1):
        raise ValueError("Role or side")
    return 0 if not role else 1 + ((role - 1) ^ side)


def emit(label, side):
    c, r = label
    k = flip(c, side)
    if k == 0:
        return 0
    if k < 3:
        return ["ease", k - 1, min(0.5, max(0.0, math.expm1(r)))]
    return ["gather", k - 3, min(3.0, max(1.1, math.exp(r)))]


def named_keys(mask, seams, stitches):
    names = {name(i): k[0] for i, k in enumerate(sorted(mask))}
    result = []
    for a, b, f in stitches:
        u = (names[a[0]], a[1])
        v = (names[b[0]], b[1])
        side = int(u > v)
        (p, i), (q, j) = sorted([u, v])
        group = seams[p, q]
        if (i, j, side * 2 + f) not in group:
            raise ValueError("Program address drift")
        result.append((p, q, group, i, j))
    return result


def fit(data, paired, n):
    meta = read(data / "protocol.json")
    src = paired / "geometry.train.jsonl"
    if not (
        meta["paired"] == digest(paired / "paired.json")
        and not meta["pilot"]
        and read(paired / "paired.json")["train"]["geometry"]["sha256"] == digest(src)
        and all(
            meta["files"][f] == digest(data / f) for f in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Training data drift")
    y = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        t = z["steps"][:, 0]
        idx = z["offsets"]
    if len(idx) != 10001 or idx[0] or idx[-1] != len(t) or len(t) != len(y):
        raise ValueError("Missing labels")
    full, local, named = defaultdict(list), defaultdict(list), defaultdict(list)
    seen = Counter()
    total = 0
    for (a, b), item in zip(
        pairwise(idx[: n + 1]), islice(records(src), n), strict=True
    ):
        g = encode(json.loads(target_of(item)))
        acts = t[a:b].tolist()
        if compile_actions(g) != acts or item["split"] != "train":
            raise ValueError("Nontraining or unsynchronized")
        key, stitches, slots = addresses(acts)
        names = named_keys([k for k in g if len(k) == 1], g, stitches)
        seen[key] += 1
        for (pos, side, ctx), k in zip(slots, names, strict=True):
            c, x = y[a + pos]
            if c != int(c) or not math.isfinite(x):
                raise ValueError("Invalid label")
            cell = (flip(int(c), side), float(x))
            full[key, pos].append(cell)
            local[ctx].append(cell)
            named[k].append(cell)
            total += 1

    def votes(d):
        return {
            k: (vote(v), vote([(0 if c < 3 else c - 2, x) for c, x in v]))
            for k, v in d.items()
        }

    print("training", n, total, len(full), len(local), len(named), flush=True)
    return seen, votes(full), votes(local), {k: vote(v) for k, v in named.items()}


def predict(net, v, bank):
    seen, full, local, named = bank
    masks, seams = restore(net, v, False)
    key, stitches, slots = addresses(v["actions"])
    ids = named_keys(masks, seams, stitches)
    old, anonymous, bundle = [], [], []
    count = 0
    for (pos, side, ctx), k in zip(slots, ids, strict=True):
        if seen[key]:
            label, previous = full[key, pos]
        else:
            count += int(ctx not in local)
            label, previous = local.get(ctx, ((0, 0.0), (0, 0.0)))
        old.append(code(previous, side))
        anonymous.append(emit(label, side))
        bundle.append(emit(named[k], side))
    return (
        stitches,
        old,
        {"anonymous": anonymous, "bundle": bundle},
        int(bool(seen[key])),
        count,
    )


def run(data, paired, fit_dir, decoded, draw, out, first):
    dm, df = inputs(decoded, "all", "decode_boundary_bundles")
    xm, xf = inputs(draw, "all", "draw_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == xm["paired"] == digest(paired / "paired.json")
        and dm["fit"] == digest(fit_dir / "all/done.json")
        and read(fit_dir / "protocol.json")["data"] == digest(data / "protocol.json")
        and xm["decoded"] == digest(decoded / "protocol.json")
    ):
        raise ValueError("Study drift")
    net = read(fit_dir / "all/done.json")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "action_lookup",
                    "boundary_bundles",
                    "audit_boundary_bundles",
                    "anonymous_pattern",
                    "draw_port_stream",
                    "panel_interfaces",
                )
            ),
            "data": digest(data / "protocol.json"),
            "paired": dm["paired"],
            "draw": digest(draw / "all/done.json"),
            "decoded": digest(decoded / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    if first:
        fit(data, paired, 128)
    bank = fit(data, paired, 10000)
    files = {}
    pilot = None if first else inputs(out, "first", "read_bundle_roles")[1]
    stats = {
        m: {
            "method": m,
            "n": 0,
            "valid": 0,
            "known": 0,
            "default": 0,
            "requests": 0,
            "equal": 0,
            "ease": 0,
            "gather": 0,
            "reuse": 0,
        }
        for m in ("anonymous", "bundle")
    }
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        a = checked(decoded, df, i)
        d = checked(draw, xf, i)
        if d["input"] != df[k]:
            raise ValueError("Wrong prediction")
        e = d["entries"][d["owners"]["joint"]]
        z = {"rank": i, "source": stamp, "draw": xf[k], "codes": {}, "owners": {}}
        for s in stats.values():
            s["n"] += 1
        if e["drawing"]["status"] == "ok":
            pairs, old, policies, known, default = predict(
                net, a["plans"]["joint"], bank
            )
            if (
                compact(e["drawing"]["geometry"]["stitches"]) != compact(pairs)
                or old != e["codes"]["lookup"]
            ):
                raise ValueError("Anonymous control failed to reproduce")
            owners = {compact(v): m for m, v in e["codes"].items()}
            for m, codes in policies.items():
                owner = owners.setdefault(compact(codes), m)
                z["codes"][m] = codes
                z["owners"][m] = owner
                r = stats[m]
                r["valid"] += 1
                r["known"] += known
                r["default"] += default if m == "anonymous" else 0
                r["reuse"] += int(owner != m)
                for op in codes:
                    r["requests"] += 1
                    r[op[0] if op else "equal"] += 1
        if pilot and i <= 120 and checked(out, pilot, i) != z:
            raise ValueError("Pilot drift")
        record_json(out / k, z)
        files[k] = digest(out / k)
    finish(
        out, "first" if first else "all", files, {"counts.csv": list(stats.values())}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["data", "paired", "fit_dir", "decoded", "draw", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
