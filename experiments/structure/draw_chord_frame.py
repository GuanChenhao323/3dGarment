"""Seal late-closure drawings from the component-supervised vector heads."""

import argparse
from pathlib import Path

import torch
from draw_panel_vectors import proposals
from predict_receiver import solve

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_ease_veto as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import train_chord_frame as fit_frame

SPEC = fit_frame.SPEC
STUDY = "draw_chord_frame"
ARCHIVES = src.ARCHIVES
ARMS = ("free", *fit_frame.MODES)


def unchanged(original, drawing):
    if drawing["status"] != "ok":
        return

    def strip(obj):
        return {
            **obj,
            "panels": [
                {k: v for k, v in p.items() if k != "verts"} for p in obj["panels"]
            ],
        }

    if strip(original["geometry"]) != strip(drawing["geometry"]):
        raise ValueError("Non-vertex change")


def draw(ctx, layers, i, t, raw, dec, pilot):
    net, x, cls, _, vec, _ = ctx
    item = raw["entries"]["separate"]
    rules = item["rules"]
    if rules != dec["base"]:
        raise ValueError("Changed declarations")
    entries = {}
    for k in ARMS if pilot else fit_frame.MODES:
        heads = vec if k == "free" else {**vec, "free": layers[k]}
        draft = proposals(net, x[i - 1 : i], t, heads, cls, item["drawing"], rules)
        d = draft["late"]["drawing"]
        unchanged(item["drawing"], d)
        solution = (
            solve(d, {"independent": rules})["independent"]
            if d["status"] == "ok"
            else {"status": "generation_rejected"}
        )
        entry = {"drawing": d, "solution": solution, "rules": rules}
        if k == "free":
            if draft["free"] != raw["free"] or model.compact(entry) != model.compact(
                item
            ):
                raise ValueError("Original changed")
        else:
            entries[k] = {
                **entry,
                "unlinked": draft["free"],
                "goals": draft["late"].get("goal"),
            }
    return {"entries": entries}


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
    layers = fit_frame.load(root, prior)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "fit": old.digest(root / fit_frame.STUDY / "full/done.json"),
        "fit_code": old.digest(Path(fit_frame.__file__)),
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
            z = draw(ctx, layers, i, a["plans"]["joint"]["actions"], item, dec, i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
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
