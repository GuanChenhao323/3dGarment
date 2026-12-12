"""Generate anonymous topology, continuous panels and crossed seam proposals using images alone."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from anonymous_model import Anonymous
from anonymous_pattern import SCALE, context, decode_rule, draw
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from summarize_visual_mates import write

from sewable.gen.stitch_program import ARMS, compact, expand


def trajectory(actions):
    return torch.tensor(
        [[t, *s[:3]] for t, s in zip(actions, context(actions), strict=True)],
        dtype=torch.long,
    )


def reconstruct(actions, scores, values, rules):
    coords = np.sinh(np.asarray(values, dtype=float)) * SCALE
    kinds = np.asarray(scores).argmax(axis=-1)
    geometry, order = draw(actions, kinds, coords)
    labels = {}
    for arm in ARMS:
        codes = [decode_rule(rules[arm][i]) for i in order]
        expand(geometry, codes)
        labels["visual_" + arm] = codes
    return geometry, labels


@torch.no_grad()
def propose(models, images, arm, constrained):
    model = models[arm]
    raw = model.propose(images, constrained)
    generated = []
    labels = []
    for i, r in enumerate(raw):
        src = {"rank": i + 1, "status": r["status"]}
        prop = src.copy()
        if r["status"] == "ok":
            actions = r["actions"]
            steps = trajectory(actions)[None, :]
            lengths = torch.tensor([len(actions)])
            results = {
                a: net(images[i : i + 1], steps, lengths) for a, net in models.items()
            }
            _, kind, values, _ = results[arm]
            g, codes = reconstruct(
                actions,
                kind[0].numpy(),
                values[0].numpy(),
                {k: v[3][0].numpy() for k, v in results.items()},
            )
            src["geometry"] = g
            prop.update(codes)
            try:
                parse_output(compact(g), "geometry")
            except ERRORS as e:
                src.update(status="generation_rejected", reason=str(e))
                prop.update(status="generation_rejected")
        generated.append(src)
        labels.append(prop)
    return raw, generated, labels


def models_and_data(features, data, fit):
    m = read(data / "protocol.json")
    cfg = read(fit / "protocol.json")
    blocks = [
        digest(path.with_suffix(".json"))
        for s, size in (
            ("train", 128 if m["pilot"] else 10000),
            ("val", 128 if m["pilot"] else 500),
        )
        for _, path in parts(features, s, size)
    ]
    if (
        cfg["code"] != digest(Path(__file__).with_name("train_anonymous.py"))
        or cfg["model"] != digest(Path(__file__).with_name("anonymous_model.py"))
        or cfg["data"] != digest(data / "protocol.json")
        or m["features"] != digest(features / "protocol.json")
        or blocks != m["blocks"]
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in m["sources"].items()
        )
    ):
        raise ValueError("Changed image study")
    x = torch.from_numpy(load(features, "val", m["pilot"]))
    models = {}
    proofs = {}
    shared = None
    for arm in ARMS:
        base = fit / arm
        path = base / "final.pt"
        info = read(base / "done.json")
        if (
            info["config"] != digest(fit / "protocol.json")
            or info["arm"] != arm
            or info["weights"] != digest(path)
            or info["epochs"] != cfg["epochs"]
            or len(info["orders"]) != cfg["epochs"]
        ):
            raise ValueError("Incomplete training")
        state = torch.load(path, map_location="cpu", weights_only=True)
        images = ((x - state["mean"]) / state["std"]).clamp(-5, 5)
        if shared is None:
            shared = (images, info["orders"])
        elif not torch.equal(shared[0], images) or shared[1] != info["orders"]:
            raise ValueError("Unpaired networks")
        net = Anonymous(x.shape[1])
        net.load_state_dict(state["net"])
        models[arm] = net.eval()
        proofs[arm] = digest(base / "done.json")
    return models, images, proofs


def run(features, data, fit, out):
    torch.set_num_threads(1)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Keep outputs at home")
    models, images, proofs = models_and_data(features, data, fit)
    out.mkdir(exist_ok=False, parents=True)
    files = {}
    rows = []
    for arm in ARMS:
        for mode in ("unmasked", "legal"):
            actions, drawings, labels = propose(models, images, arm, mode == "legal")
            sub = out / arm / mode
            sub.mkdir(parents=True)
            for filename, records in (
                ("actions", actions),
                ("draw", drawings),
                ("rules", labels),
            ):
                path = sub / (filename + ".json")
                record_json(path, records)
                files[str(path.relative_to(out))] = digest(path)
            stats = Counter(r["status"] for r in drawings)
            if len(drawings) != sum(
                stats[k] for k in ("ok", "illegal", "limit", "generation_rejected")
            ):
                raise ValueError("Missing generation")
            row = {
                "arm": arm,
                "mode": mode,
                "n": len(actions),
                **{
                    k: stats[k]
                    for k in ("ok", "illegal", "limit", "generation_rejected")
                },
                "overridden": (
                    sum(int(r["masked"] > 0) for r in actions) if mode == "legal" else 0
                ),
                "unique_plans": len(
                    {tuple(r["actions"]) for r in actions if r["status"] == "ok"}
                ),
                "proposed_links": sum(
                    len(r["geometry"]["stitches"]) for r in drawings if "geometry" in r
                ),
            }
            rows.append(row)
            print(row, flush=True)
    write(out / "summary.csv", rows)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "model": digest(fit / "protocol.json"),
            "training": proofs,
            "data": digest(data / "protocol.json"),
            "files": files,
            "pilot": read(data / "protocol.json")["pilot"],
            "parser": digest(Path(__file__).with_name("score_stitch_program.py")),
            "paired": read(data / "protocol.json")["paired"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
