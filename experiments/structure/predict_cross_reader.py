"""Cross frozen instruction logits with two independently generated layouts."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from sewable.gen.stitch_program import compact

exe = store.prior.exe
spatial = exe.spatial
dec = exe.dec
STUDY = "cross_reader_draw"
SPEC = Path("docs/crossed-readers.md")
LAYOUTS = ("height", "marginal")
READERS = ("mode", "image", "shift")
ARCHIVES = {
    spatial.STUDY: store.plans.HEIGHT,
    store.plans.STUDY: "5617c4381745c18da65389752a8eb4e4ef815b1d15c4d2ecb3bead3999830676",
    store.prior.STUDY: "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9",
    store.STUDY: "5853bf71da026cf0c9c16abec02e65ed7e218824ba771d5d9b87906e4db5384b",
}


def entries(items, sig):
    height, marg, h, m = items
    if (
        marg["input"] != sig[spatial.STUDY]
        or h["input"][spatial.STUDY] != sig[spatial.STUDY]
        or any(m["input"][k] != sig[k] for k in list(ARCHIVES)[:3])
    ):
        raise ValueError("Unpaired plans")
    result = {}
    for name, plans, draw in zip(LAYOUTS, (height, marg), (h, m), strict=True):
        plan = plans["plans"][name]
        owner = draw["owners"][name]
        if owner is None:
            if "actions" in plan:
                raise ValueError("Missing drawing")
            result[name] = (plan, None)
            continue
        record = draw["entries"][owner]
        d = record["drawing"]
        if d["status"] == "ok" and (
            plan["stitches"] != d["geometry"]["stitches"]
            or record["rules"][name + "_mode"] != plan["mode"]
            or record["rules"][name + "_predicted"] != plan["operations"]
        ):
            raise ValueError("Drawing drift")
        result[name] = (plan, record)
    return result


def generate(i, items, sig, decoder, bank, z):
    out = {}
    for name, (plan, entry) in entries(items, sig).items():
        if entry is None or entry["drawing"]["status"] != "ok":
            out[name] = {
                "rejection": plan["failure"]
                if entry is None
                else entry["drawing"]["status"]
            }
            continue
        rules = {"mode": plan["mode"]}
        for k, j in (("image", i - 1), ("shift", (i - 1 + 250) % 500)):
            r = dec.attach(decoder, plan, bank, z[j])
            if (
                r["stitches"] != plan["stitches"]
                or r["actions"] != plan["actions"]
                or compact(r["mode"]) != compact(rules["mode"])
            ):
                raise ValueError("Changed partners or lookup")
            rules[k] = r["operations"]
        if compact(rules["image" if name == "height" else "mode"]) != compact(
            plan["operations"]
        ):
            raise ValueError("Frozen reader changed")
        out[name] = {"rules": rules}
    return {"outputs": out}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, paired = spatial.load_bank(
        root, features, data, serial, plain, tower, cells, exe.FIT
    )
    for k in ARCHIVES:
        if read(root / k / "protocol.json")["paired"] != paired:
            raise ValueError("Training mismatch")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    tag = {
        "archives": ARCHIVES,
        "paired": paired,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": exe.FIT,
        "modules": [digest(Path(mod.__file__)) for mod in (spatial, dec, exe, store)],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "decode_boundary_bundles",
                "propose_bundle_graphs",
                "read_bundle_roles",
            )
        ),
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(
            i, items, sig, decoder, m["bank"], scores["height"][0]
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
