"""Image-only rollout with a shared causal planner followed by frozen slot heads."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import LIMIT
from mate_image_features import load
from panel_slots import ARMS
from predict_slots import assemble, combine, models, pairings, query
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from train_layout import Planner

from sewable.gen.stitch_program import compact


def restore(features, fit, plan, images):
    ck = plan / "final.pt"
    proof = read(plan / "done.json")
    cfg = read(plan / "protocol.json")
    if (
        cfg["fit"] != digest(fit / "protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("train_layout.py"))
        or proof["source"] != digest(plan / "protocol.json")
        or proof["weights"] != digest(ck)
        or proof["orders"] != read(fit / "plain/done.json")["orders"]
    ):
        raise ValueError("Wrong planner")
    s = torch.load(ck, map_location="cpu", weights_only=True)
    x = torch.from_numpy(load(features, "val", read(fit / "protocol.json")["pilot"]))
    if not torch.equal(images, ((x - s["mean"]) / s["std"]).clamp(-5, 5)):
        raise ValueError("Mismatched preprocessing")
    model = Planner(images.shape[1])
    model.load_state_dict(s["net"])
    return model.eval()


@torch.no_grad()
def draw(nets, x, a, sizes, i):
    src = {"rank": i, "sizes": sizes, "status": "limit"}
    rules = {"rank": i}
    if sum(sizes) + len(sizes) <= LIMIT:
        z = {k: m.encoder(x) for k, m in nets.items()}
        pairs, flips, pos, bind = pairings(nets[a], z[a], a, sizes)
        src.update(
            status="generation_rejected",
            pairs=[[*p, f] for p, f in zip(pairs, flips, strict=True)],
        )
        if pairs:
            g = assemble(sizes, pairs, flips, pos)
            src["geometry"] = g
            try:
                parse_output(compact(g), "geometry")
            except ERRORS as exc:
                src["reason"] = str(exc)
            else:
                src["status"] = "ok"
            for b in ("geometry", "program"):
                raw = query(nets[b], z[b], b, sizes, bind)[3][0].numpy()
                rules["visual_" + b] = [combine(raw[j], raw[k]) for j, k in pairs]
    rules["status"] = src["status"]
    return {"draw": src, "rules": rules}


def run(features, data, fit, plan, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    nets, x, proofs = models(features, data, fit)
    model = restore(features, fit, plan, x)
    sizes = model.greedy(x)
    cfg = read(fit / "protocol.json")
    if len(sizes) != (32 if cfg["pilot"] else 500):
        raise ValueError("Missing predictions")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": cfg["paired"],
            "pilot": cfg["pilot"],
            "source": digest(fit / "protocol.json"),
            "training": proofs,
            "plan": digest(plan / "done.json"),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "predict_slots",
                    "train_layout",
                    "score_stitch_program",
                    "slot_net",
                    "panel_slots",
                    "edge_program",
                    "anonymous_pattern",
                )
            },
        },
    )
    files = {}
    for a in ARMS:
        (out / a).mkdir(exist_ok=True)
    for i, v in enumerate(sizes, 1):
        for a in ARMS:
            f = f"{a}/case_{i:03d}.json"
            record_json(out / f, draw(nets, x[i - 1 : i], a, v, i))
            files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(sizes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "plan", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
