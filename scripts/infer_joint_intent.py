"""Cross the two joint heads with either generated topology, without reference geometry."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from decode_image_incidence import Decoder
from fit_joint_intent import Joint
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json

from sewable.core.constraints import GATHER_MIN
from sewable.gen.stitch_program import ARMS, expand


def code(a, b, output):
    if len(output) != 10 or not all(map(math.isfinite, output)) or a == b:
        raise ValueError("Invalid rule head")
    c = int(np.argmax(output[:5]))
    if c == 0:
        return 0
    # The network is indexed by lexicographic address. The program uses actual stitch order.
    side = int((c in (2, 4)) != (a > b))
    v = math.exp(float(output[5 + c]))
    if c < 3:
        return ["ease", side, max(0.0, min(0.5, v - 1))]
    return ["gather", side, max(1.0 + GATHER_MIN, v)]


def run(features, study, arm, graphs, draw, out):
    torch.set_num_threads(1)
    cfg = read(study / "protocol.json")
    draft = read(draw / "protocol.json")
    plan = read(graphs / "protocol.json")
    pilot = cfg["pilot"]
    blocks = [
        digest(p.with_suffix(".json"))
        for k, n in (("train", 128 if pilot else 10000), ("val", 128 if pilot else 500))
        for _, p in parts(features, k, n)
    ]
    if (
        blocks != cfg["blocks"]
        or cfg["code"] != digest(Path(__file__).with_name("fit_joint_intent.py"))
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in cfg["sources"].items()
        )
        or plan["fit"] != digest(study / arm / "protocol.json")
        or plan["graphs"] != digest(graphs / "graphs.json")
        or draft["graphs"] != digest(graphs / "protocol.json")
        or draft["method"] != "joint"
        or draft["pilot"] != pilot
        or plan["pilot"] != pilot
        or draft["predictions"] != digest(draw / "predictions.json")
    ):
        raise ValueError("Changed drawing or fit")
    images = torch.from_numpy(load(features, "val", pilot))
    records = read(draw / "predictions.json")
    rows = [{"rank": r["rank"], "status": r["status"]} for r in records]
    if [r["rank"] for r in rows] != list(range(1, len(images) + 1)):
        raise ValueError("Unpaired images")
    weights = {}
    saved = read(study / arm / "protocol.json")
    decoder = Decoder(saved["vocabulary"])
    lut = {key: i for i, key in enumerate(decoder.v)}
    slots = []
    for i, (record, graph) in enumerate(
        zip(records, read(graphs / "graphs.json"), strict=True)
    ):
        if graph["rank"] != i + 1 or record["status"] not in (
            graph["joint"]["status"],
            "generation_rejected",
        ):
            raise ValueError("Draft and graph disagree")
        if record["status"] != "ok":
            continue
        g = record["geometry"]
        if g["stitches"] != sorted(graph["joint"]["stitches"]):
            raise ValueError("Changed stitch")
        for a, b, f in g["stitches"]:
            x, y = sorted((a, b))
            slots.append((i, lut[("seam", *x, *y, f)], a, b))
    local = torch.tensor([x[0] for x in slots], dtype=torch.long)
    links = torch.tensor([x[1] for x in slots], dtype=torch.long)
    for head in ARMS:
        base = study / head
        info = read(base / "protocol.json")
        if (
            info["joint"] != digest(study / "protocol.json")
            or info["arm"] != head
            or info["batches"] != saved["batches"]
            or info["vocabulary"] != saved["vocabulary"]
            or info["blocks"] != blocks
            or any(digest(base / k) != v for k, v in info["files"].items())
        ):
            raise ValueError("Unmatched paired model")
        weights[head] = digest(base / "protocol.json")
        state = torch.load(base / "net.pt", map_location="cpu", weights_only=True)
        model = Joint(images.shape[1], decoder)
        model.load_state_dict(state["model"])
        model.eval()
        with torch.no_grad():
            h = model.trunk(((images - state["mean"]) / state["std"]).clamp(-5, 5))
            if not np.allclose(
                model.probability(h).numpy(),
                np.load(base / "prob.npy", allow_pickle=False),
                atol=1e-6,
                rtol=0,
            ):
                raise ValueError("Inference failed to reproduce probabilities")
            values = model.rules(h, local, links).numpy()
        method = "visual_" + head
        for (i, _, a, b), v in zip(slots, values, strict=True):
            rows[i].setdefault(method, []).append(code(a, b, v))
        for row, r in zip(rows, records, strict=True):
            if row["status"] == "ok":
                expand(r["geometry"], row[method])
    out.mkdir(parents=True, exist_ok=False)
    record_json(out / "rules.json", rows)
    record_json(
        out / "protocol.json",
        {
            "pilot": pilot,
            "code": digest(Path(__file__)),
            "weights": weights,
            "source_arm": arm,
            "drawing": digest(draw / "protocol.json"),
            "rules": digest(out / "rules.json"),
            "joint": digest(study / "protocol.json"),
        },
    )
    print(arm, len(rows), len(slots), sum(r["status"] == "ok" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "study", "arm", "graphs", "draw", "out"):
        if name == "arm":
            p.add_argument(name, choices=ARMS)
        else:
            p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
