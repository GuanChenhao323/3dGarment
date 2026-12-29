"""Decode on the exact Free geometry, before reading signed outcomes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from score_stitch_program import parse_output

from experiments.structure import command_windows as win
from experiments.structure import predict_program_mixture as pred
from sewable.gen.stitch_program import compact, expand

store = pred.store
STUDY = "window_predictions"
SPEC = Path("docs/mixture-windows.md")
ARCHIVES = {
    pred.STUDY: "4d9bb2736c6e6f4a09e7badf19c6b80828f5f27b1500f5af923770ec0bff5821",
    **pred.ARCHIVES,
    "panel_tuple_draw": "7b195c42a7640d783ba4c3163f489b355e6db6b3a8e8a9dc70a7689a3d63832c",
    "draw_height_programs": "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9",
}


def generate(ctx, i, items, sig):
    old, new, original, draw, height = items
    if (
        any(old["input"][k] != sig[k] for k in pred.ARCHIVES)
        or draw["input"]["panel_tuple_plans"] != sig["panel_tuple_plans"]
        or height["input"]["height_draw"] != sig["height_draw"]
    ):
        raise ValueError("Source alignment")
    slots, x, nets, lut = ctx
    windows = win.Windows(lut)
    outputs = {}
    cache = {}
    for arm, previous in old["predictions"].items():
        p = (original if arm == "height" else new)["plans"][arm]
        d = height if arm == "height" else draw
        obj = d["entries"][d["owners"][arm]]["drawing"]["geometry"]
        key = (tuple(p["picks"]), compact(obj))
        if key not in cache:
            rows, stitches, _ = slots.layout(p["picks"], p["actions"])
            if not stitches == p["stitches"] == obj["stitches"]:
                raise ValueError("Stitch drift")
            raw = parse_output(key[1], "geometry")[0]
            lengths = np.array(
                [
                    [raw.edge(tuple(a)).length(), raw.edge(tuple(b)).length()]
                    for a, b, _ in stitches
                ]
            )
            local = windows.intervals(lengths)
            fixed = windows.intervals(np.full_like(lengths, 150.0))
            ids, cols = pred.model.pack([rows])
            out = {}
            replay = {}
            for k, net in nets.items():
                gate, parts = net(x[i - 1 : i], ids, cols)
                lp = pred.model.distribution(parts)
                choices, best, _ = pred.model.decode(gate[0], lp)
                replay[k] = [lut[t] for t in choices[0 if k == "independent" else best]]
                g = gate[0].double().numpy()
                v = lp.double().numpy()
                if k == "independent":
                    out["separate"] = windows.choose(g, v, local)[0]
                    out["constant"] = windows.choose(g, v, fixed)[0]
                else:
                    out["numbers"] = windows.choose(g, v, local, replay[k])[0]
                    out["local"] = windows.choose(g, v, local)[1]
                    out["fixed"] = windows.choose(g, v, fixed)[1]
            for codes in out.values():
                expand(obj, codes)
            cache[key] = out, replay
        out, replay = cache[key]
        if any(previous[k] != v for k, v in replay.items()):
            raise ValueError("Atom replay changed")
        outputs[arm] = out
    return {"predictions": outputs}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / pred.STUDY / "protocol.json")
    if cfg["code"] != digest(Path(pred.__file__)):
        raise ValueError("Atom model drift")
    ctx, paired = pred.restore(
        features, data, serial, plain, root, tower, cells, cfg["fit"]
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": paired,
        "archives": ARCHIVES,
        "modules": [digest(Path(m.__file__)) for m in (win, pred, pred.model, store)],
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, i, items, sig),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.train.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)

    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
