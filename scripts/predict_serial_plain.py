"""Generate from a plain serial checkpoint. Seal geometry before evaluating any auxiliary head."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, decode_rule, draw, plan
from mate_image_features import load
from predict_anonymous import models_and_data, trajectory
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from summarize_visual_mates import write
from train_serial_plain import Plain, provenance

from sewable.gen.stitch_program import compact, expand


@torch.no_grad()
def render(model, x, path, rank):
    out = {"rank": rank, "status": path["status"]}
    if path["status"] != "ok":
        return out
    tokens = path["actions"]
    _, kind, value = model(x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    coords = np.sinh(value[0].numpy().astype(float)) * SCALE
    g, _ = draw(tokens, kind[0].argmax(1).tolist(), coords)
    out["geometry"] = g
    try:
        parse_output(compact(g), "geometry")
    except ERRORS as e:
        out.update(status="generation_rejected", reason=str(e))
    return out


@torch.no_grad()
def cross(nets, x, path, row):
    answer = {"rank": row["rank"], "status": row["status"]}
    if row["status"] != "ok":
        return answer
    tokens = path["actions"]
    names, seams, order = plan(tokens)
    if seams != row["geometry"]["stitches"] or names != [
        p["name"] for p in row["geometry"]["panels"]
    ]:
        raise ValueError("Predicted topology changed")
    for k, net in nets.items():
        logits = net(x, trajectory(tokens)[None], torch.tensor([len(tokens)]))[3][
            0
        ].numpy()
        labels = [decode_rule(logits[j]) for j in order]
        expand(row["geometry"], labels)
        answer["visual_" + k] = labels
    return answer


def run(features, data, serial, fit, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg = provenance(features, data, serial)
    ck = fit / "final.pt"
    proof = read(fit / "done.json")
    if (
        cfg != read(fit / "protocol.json")
        or proof["source"] != digest(fit / "protocol.json")
        or proof["weights"] != digest(ck)
        or len(proof["history"]) != cfg["inputs"]["epochs"]
    ):
        raise ValueError("Unverified plain checkpoint")
    state = torch.load(ck, map_location="cpu", weights_only=True)
    x = torch.from_numpy(load(features, "val", cfg["pilot"]))
    x = ((x - state["mean"]) / state["std"]).clamp(-5, 5)
    if len(x) != (32 if cfg["pilot"] else 500):
        raise ValueError("Lost images")
    net = Plain(x.shape[1])
    net.load_state_dict(state["net"])
    net.eval()
    out.mkdir(parents=True, exist_ok=True)
    paths = net.propose(x, True)
    drawings = [render(net, x[i : i + 1], p, i + 1) for i, p in enumerate(paths)]
    if len(drawings) != len(x):
        raise ValueError("Incomplete generation")
    record_json(out / "paths.json", paths)
    record_json(out / "draw.json", drawings)
    record_json(
        out / "sealed.json",
        {
            "code": digest(Path(__file__)),
            "fit": digest(fit / "done.json"),
            "source": cfg["source"],
            "paired": cfg["paired"],
            "pilot": cfg["pilot"],
            "files": {k: digest(out / k) for k in ("paths.json", "draw.json")},
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "train_serial_plain",
                    "predict_anonymous",
                    "anonymous_model",
                    "anonymous_pattern",
                    "score_stitch_program",
                )
            },
        },
    )
    print("sealed", len(drawings), flush=True)
    nets, img, proofs = models_and_data(features, data, serial)
    if not torch.equal(x, img):
        raise ValueError("Unmatched image preprocessing")
    rows = [
        cross(nets, img[i : i + 1], p, r)
        for i, (p, r) in enumerate(zip(paths, drawings, strict=True))
    ]
    record_json(out / "rules.json", rows)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "sealed.json"),
            "heads": proofs,
            "rules": digest(out / "rules.json"),
        },
    )
    count = Counter(r["status"] for r in drawings)
    fields = ("ok", "limit", "illegal", "generation_rejected")
    if sum(count[k] for k in fields) != len(x):
        raise ValueError("Unknown outcome")
    if not (out / "summary.csv").exists():
        write(out / "summary.csv", [dict(n=len(x), **{k: count[k] for k in fields})])
    print("complete", len(x), count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "fit", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
