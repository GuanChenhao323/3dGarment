"""Draw coordinates and project three policies on each autonomous spatial plan."""

import argparse
import json
from pathlib import Path

import draw_conditional_links as vector
import torch
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import execute_height as exe
from sewable.gen.stitch_program import compact

model = exe.spatial.archive
old = model.old
STUDY = "draw_height_programs"
SPEC = Path("docs/height-drawings.md")
ARCHIVES = {
    "height_draw": "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab",
    **exe.CONTROLS,
}
ARMS = ("height", "mean", "reverse", "regional")
POLICIES = ("equal", "mode", "predicted")


def free(ctx, i, t):
    net, x, cls, rec, vec, _ = ctx
    img = x[i - 1 : i]
    raw = vector.render_choice(net, img, cls, rec, t, i, 1.1)["drawing"]
    if raw["status"] != "ok":
        return raw
    zeros = [0] * len(raw["geometry"]["stitches"])
    return vector.proposals(net, img, t, vec, cls, raw, zeros)["free"]["drawing"]


def collect(plans):
    owners = {}
    groups = {}
    streams = {}
    for arm in ARMS:
        p = plans[arm]
        t = p.get("actions")
        if not t:
            if "failure" not in p:
                raise ValueError("Unrecorded rejection")
            owners[arm] = None
            continue
        k = streams.setdefault(tuple(t), arm)
        owners[arm] = k
        g = groups.setdefault(
            k,
            {
                "actions": t,
                "rules": {"equal": [0] * len(p["stitches"])},
                "stitches": p["stitches"],
            },
        )
        if p["stitches"] != g["stitches"] or any(
            len(p[m]) != len(g["stitches"]) for m in ("operations", "mode")
        ):
            raise ValueError("Incorrect stitch addresses")
        for name, key in (("mode", "mode"), ("predicted", "operations")):
            g["rules"][arm + "_" + name] = p[key]
    return owners, groups


def generate(ctx, i, items, sig):
    source, regional, typed, legacy, draw, neutral = items
    if not (
        source["input"] == sig["regional_draw"]
        and regional["input"] == sig["typed_draw"]
        and all(typed["input"][k] == sig[k] for k in exe.legacy.SOURCE)
        and legacy["input"] == draw["input"] == neutral["input"]["plans"]
        and neutral["input"]["draw"] == sig["draw"]
    ):
        raise ValueError("Archive alignment")
    plans = {**source["plans"], "regional": regional["plans"]["typed"]}
    joint = legacy["plans"]["joint"]["actions"]
    base = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
    if i <= 8 and compact(free(ctx, i, joint)) != compact(base):
        raise ValueError("Free reproduction failed")
    owners, groups = collect(plans)
    entries = {}
    for k, g in groups.items():
        same = g["actions"] == joint
        d = base if same else free(ctx, i, g["actions"])
        entry = {"drawing": d, "baseline": int(same)}
        if d["status"] == "ok":
            if d["geometry"]["stitches"] != g["stitches"]:
                raise ValueError("Generated stitch order changed")
            cache = (
                exe.cache(neutral, typed) if same else {"rules": {}, "solutions": {}}
            )
            entry.update(exe.legacy.transfer(d, cache, g["rules"]))
        entries[k] = entry
    return {"owners": owners, "entries": entries}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    root,
    paired,
    full,
    published,
):
    old.private(root)
    arc = {k: old.bind(root / k, h) for k, h in ARCHIVES.items()}
    weights = [digest(p / "done.json") for p in (plain, relations, fit, prior, trained)]
    if weights != read(root / "draw/protocol.json")["weights"] or read(
        root / "height_draw/protocol.json"
    )["paired"] != digest(paired / "paired.json"):
        raise ValueError("Changed weights")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "paired": digest(paired / "paired.json"),
        "modules": [
            digest(Path(m.__file__)) for m in (old, model, exe, vector, exe.legacy)
        ],
        "helpers": signature(
            (
                "draw_panel_vectors",
                "draw_prefix_beam",
                "predict_receiver",
                "solve_local_seam_graph",
                "train_panel_vectors",
                "train_pair_readout",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol drift")
    if full:
        old.base.check(out, "first")
    h = digest(out / "protocol.json")
    ctx = model.context(
        features, data, serial, plain, relations, fit, prior, trained, paired
    )
    rows = []
    count = 0
    for i in range(1, 501 if full else 9):
        name = f"case_{i:03d}.json"
        sig = {k: idx[name] for k, idx in arc.items()}
        p = out / name
        if i > 8 and not published and p.exists():
            row = read(p)
            if row.pop("source") != h or row["rank"] != i or row["input"] != sig:
                raise ValueError("Changed restart")
        else:
            items = [old.checked(root / k, idx, i) for k, idx in arc.items()]
            row = {"rank": i, "input": sig, **generate(ctx, i, items, sig)}
            if not published and not p.exists():
                tmp = p.with_suffix(".pending")
                try:
                    record_json(tmp, json.loads(compact({"source": h, **row})))
                    tmp.replace(p)
                finally:
                    tmp.unlink(missing_ok=True)
        rows.append(row)
        count += sum(v.get("computed", 0) for v in row["entries"].values())
        if i == 8:
            model.save(out, "first", rows, published)
        if i <= 8 or i % 25 == 0:
            print(i, count, flush=True)
    if full:
        model.save(out, "all", rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "root",
        "paired",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
