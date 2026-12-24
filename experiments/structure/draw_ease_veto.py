"""Reclose only changed Joint drawings with a fixed Free head and projection."""

import argparse
from pathlib import Path

import torch
from draw_panel_vectors import proposals
from predict_receiver import solve

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import predict_ease_veto as src

SPEC = src.SPEC
STUDY = "draw_ease_veto"
ARCHIVES = {
    src.STUDY: "bb55acd8db0d27436bfd7b813264681497c105d51288bddef196d421e7b440a2",
    "plans": src.ARCHIVES["plans"],
    "draw": src.ARCHIVES["draw"],
}


def groups(dec):
    seen = {}
    return {k: seen.setdefault(tuple(dec["remove"][k]), k) for k in src.ARMS}


def draw(ctx, i, t, raw, dec, pilot):
    net, x, cls, _, vec, _ = ctx
    item = raw["entries"]["separate"]
    owners = groups(dec)
    entries = {}
    for k, v in owners.items():
        if k != v or (k == "keep" and not pilot):
            continue
        rules, _ = src.commands(dec, k)
        trial = proposals(net, x[i - 1 : i], t, vec, cls, item["drawing"], rules)
        d = trial["late"]["drawing"]
        if trial["free"] != raw["free"] or (
            d["status"] == "ok"
            and d["geometry"]["stitches"] != item["drawing"]["geometry"]["stitches"]
        ):
            raise ValueError("Changed free coordinates or stitches")
        sol = (
            solve(d, {"independent": rules})["independent"]
            if d["status"] == "ok"
            else {"status": "generation_rejected"}
        )
        entry = {"drawing": d, "solution": sol, "rules": rules}
        if k == "keep":
            if model.compact(entry) != model.compact(item):
                raise ValueError("Changed original")
        else:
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
    published,
):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    weights = [
        old.digest(p / "done.json") for p in (plain, relations, fit, prior, trained)
    ]
    if weights != old.read(root / src.STUDY / "protocol.json")["weights"]:
        raise ValueError("Changed fit")
    ctx = model.context(
        features, data, serial, plain, relations, fit, prior, trained, paired
    )
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "paired": old.digest(paired / "paired.json"),
        "helpers": model.signature(("draw_panel_vectors", "predict_receiver")),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            dec, a, b = [old.checked(p, idx, i) for p, idx in arc]
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            if dec["input"][:2] != sig[1:] or b["input"] != sig[1]:
                raise ValueError("Wrong decision")
            item = b["drawings"][b["owners"]["joint"]]
            z = draw(ctx, i, a["plans"]["joint"]["actions"], item, dec, i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)
        print("new projections", sum(len(r["entries"]) for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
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
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
