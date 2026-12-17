"""Save the two image outputs before reference-aware competition."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_incident import ARMS, Fields, backbone, protocol


def archived(root, first=False):
    folder = root / "incident_predictions"
    part = "first" if first else "all"
    meta, files = inputs(folder, part, "predict_incident")
    fit = root / "incident_fit/all/done.json"
    if meta["fit"] != digest(fit) or meta["plan"] != digest(
        Path("docs/incident-learning.md")
    ):
        raise ValueError("Different training run")
    m = read(fit)
    outputs = {}
    for k in ARMS:
        name = part + "/" + k + ".npy"
        if digest(folder / name) != files[name]:
            raise ValueError("Changed scores")
        a = np.load(folder / name, allow_pickle=False)
        if (
            a.shape != (len(PILOT) if first else 500, sum(len(v) for _, v in m["dict"]))
            or not np.isfinite(a).all()
        ):
            raise ValueError("Invalid shape or score")
        outputs[k] = a
    return meta, m, outputs


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base = root / "incident_fit"
    p = base / "protocol.json"
    fit = base / "all/done.json"
    m = read(fit)
    stamp = protocol(data, plain, cfg, root)
    if not (
        stamp == read(p)
        and m["source"] == digest(p)
        and m["n"] == 10000
        and m["orders"] == cfg["orders"]
        and len(x) == 500
    ):
        raise ValueError("Changed study")
    out = root / "incident_predictions"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {**stamp["helpers"], **signature(("train_incident",))},
        "fit": digest(fit),
        "plan": stamp["plan"],
        "paired": cfg["paired"],
        "features": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
    }
    record_json(out / "protocol.json", meta)
    prior = None if first else archived(root, True)[2]
    fields = Fields(m["dict"])
    take = np.array(PILOT) - 1
    batch = x[take] if first else x
    part = "first" if first else "all"
    (out / part).mkdir()
    files = {}
    for k in ARMS:
        net = fields.model(x.size(1))
        path = base / "all" / (k + ".pt")
        if digest(path) != m["fits"][k]["hash"] or len(m["fits"][k]["loss"]) != 18:
            raise ValueError("Unexpected checkpoint")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval()
        logits = torch.cat([net.net(t) for t in batch.split(8)]).numpy()
        if (prior and not np.array_equal(prior[k], logits[take])) or not np.isfinite(
            logits
        ).all():
            raise ValueError("Changed pilot")
        name = part + "/" + k + ".npy"
        np.save(out / name, logits, allow_pickle=False)
        files[name] = digest(out / name)
    record_json(
        out / part / "done.json",
        {"source": digest(out / "protocol.json"), "files": files},
    )
    archived(root, first)
    print("sealed", len(batch))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
