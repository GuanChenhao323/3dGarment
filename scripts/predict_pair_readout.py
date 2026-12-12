"""Generate a complete free pattern and its directed relations using the same image backbone."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, decode_rule, draw
from predict_anonymous import trajectory
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import write
from train_pair_readout import (
    ARMS,
    Relation,
    addresses,
    backbone,
    encode,
    helpers,
    inputs,
)

from sewable.gen.stitch_program import expand


def heads(fit, plain, cfg):
    config = read(fit / "protocol.json")
    complete = read(fit / "done.json")
    if (
        config["helpers"] != helpers()
        or config["source"] != digest(plain / "done.json")
        or config["training"] != cfg
        or complete["config"] != digest(fit / "protocol.json")
    ):
        raise ValueError("Changed fit")
    models = {}
    for a in ARMS:
        f = fit / (a + ".json")
        ck = fit / (a + ".pt")
        m = read(f)
        if (
            digest(f) != complete["results"][a]
            or m["arm"] != a
            or m["source"] != complete["config"]
            or m["weights"] != digest(ck)
            or len(m["history"]) != len(cfg["orders"])
        ):
            raise ValueError("Wrong checkpoint")
        model = Relation()
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        models[a] = model.eval()
    return models


@torch.no_grad()
def predict(net, models, x, path, base, i):
    if base["rank"] != i:
        raise ValueError("Changed rank")
    out = {"rank": i, "status": base["status"]}
    if base["status"] != "ok":
        if base["status"] != path["status"] and base["status"] != "generation_rejected":
            raise ValueError("Failure mismatch")
        return out
    tokens = path["actions"]
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    g, order = draw(
        tokens, k[0].argmax(1).tolist(), np.sinh(v[0].numpy().astype(float)) * SCALE
    )
    idx = addresses(tokens)
    if idx[:, 2].tolist() != order or g != base["geometry"]:
        raise ValueError("Changed addresses or geometry")
    for a, head in models.items():
        logits = head(inputs(h[0], idx, a == "opener"))
        codes = [decode_rule(s) for s in logits.numpy()]
        expand(g, codes)
        out[a] = codes
    return out


def run(features, data, serial, plain, archive, fit, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, x, cfg = backbone(features, data, serial, plain, "val")
    models = heads(fit, plain, cfg)
    source = read(archive / "sealed.json")
    if (
        source["fit"] != digest(plain / "done.json")
        or source["paired"] != cfg["paired"]
        or source["source"] != cfg["source"]
        or any(
            digest(archive / f) != source["files"][f]
            for f in ("paths.json", "draw.json")
        )
    ):
        raise ValueError("Invalid archived drawing")
    paths = model.propose(x, True)
    if paths != read(archive / "paths.json") or len(x) != (32 if cfg["pilot"] else 500):
        raise ValueError("Image-only generation changed")
    rows = [
        predict(model, models, x[i : i + 1], path, d, i + 1)
        for i, (path, d) in enumerate(
            zip(paths, read(archive / "draw.json"), strict=True)
        )
    ]
    out.mkdir(exist_ok=True, parents=True)
    record_json(out / "rules.json", rows)
    summary = []
    for a in ARMS:
        s = Counter(
            "seam_equal" if op == 0 else op[0] for r in rows if a in r for op in r[a]
        )
        summary.append(
            {
                "arm": a,
                "n": len(rows),
                "valid": sum(a in r for r in rows),
                "predicted": sum(s.values()),
                "equal": s["seam_equal"],
                "ease": s["ease"],
                "gather": s["gather"],
            }
        )
    write(out / "summary.csv", summary)
    record_json(
        out / "sealed.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(archive / "sealed.json"),
            "fit": digest(fit / "done.json"),
            "helpers": helpers(),
            "rules": digest(out / "rules.json"),
        },
    )
    print("complete", len(rows), summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "archive", "fit", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
