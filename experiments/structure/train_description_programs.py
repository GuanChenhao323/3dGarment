"""Match description and shuffled training while retaining the Joint spatial readout."""

import argparse
from pathlib import Path

import numpy as np
import torch
import train_caption_topology as text
from predict_stitch_program import digest, read, record_json

from experiments.structure import boundary_energy as loss
from experiments.structure import train_incident as prior

height = prior.height
reg = prior.reg
SPEC = Path("docs/description-programs.md")
STUDY = "description_program_fit"
ARMS = ("aligned", "shuffled")


class OptionalText(torch.nn.Module):
    def __init__(self, image):
        super().__init__()
        self.image = image
        self.words = torch.nn.Linear(text.WIDTH, 384, bias=False)
        torch.nn.init.zeros_(self.words.weight)

    def forward(self, x, local=None):
        pixels, t = x[:, : -text.WIDTH], x[:, -text.WIDTH :]
        other = pixels if local is None else local[:, : -text.WIDTH]
        net = self.image.global_net
        z = net[0](pixels) + self.words(t)
        for layer in list(net.children())[1:]:
            z = layer(z)
        return z + self.image.local(other)


def make(width, bands):
    model = prior.controls.make(width, bands)
    model.image_init = reg.parameters(model)
    model.net = OptionalText(model.net)
    return model


def join(x, t):
    if len(x) != len(t) or t.shape[1] != text.WIDTH:
        raise ValueError("Different input rosters")
    return torch.cat([x, t * (1440**0.5 / 2)], 1)


def descriptions(words, cfg, part, train):
    if any(digest(words / k / "done.json") != h for k, h in text.HASHES.items()):
        raise ValueError("Caption source changed")
    return text.words_for(words, cfg["paired"], part, train)


def fit(path, arm, width, bands, x, obj, offsets, orders, h, ref):
    net = make(width, bands)
    init = reg.parameters(net)
    count = sum(p.numel() for p in net.parameters())
    if (
        ref["fits"]["height"]["initial"] != net.image_init
        or ref["parameters"] + 384 * text.WIDTH != count
    ):
        raise ValueError("Initialization drift")
    file = path / (arm + ".pt")
    log = path / (arm + ".json")
    meta = {"source": h, "initial": init, "parameters": count, "classes": sum(width)}
    if log.exists():
        f = read(log)
        if (
            any(f[k] != v for k, v in meta.items())
            or digest(file) != f["hash"]
            or len(f["loss"]) != len(orders)
        ):
            raise ValueError("Bad restart")
        return f
    torch.manual_seed(reg.SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    for epoch, check in enumerate(orders):
        batches = reg.batches(offsets, epoch)
        if reg.order_hash(batches) != check:
            raise ValueError("Different training order")
        total = 0.0
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            loss = obj.loss(net.net(x[idx]), idx, "joint")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        hist.append(total / len(x))
        print(arm, epoch + 1, hist[-1], flush=True)
    tmp = file.with_suffix(".pending")
    try:
        with tmp.open("xb") as f:
            torch.save(net.state_dict(), f)
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)
    info = {**meta, "loss": hist, "hash": digest(file)}
    record_json(log, info)
    return info


def stamp(root, features, tower, cells, cfg):
    return {
        "controls": prior.controls.stamp(root, features, tower, cells, cfg),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "loss": digest(Path(loss.__file__)),
        "text": text.HASHES,
        "inputs": reg.signature(
            ("train_caption_topology", "train_amount_text", "encode_amount_text")
        ),
        "helpers": [digest(Path(x.__file__)) for x in (loss.degree, prior.incident)],
    }


def run(features, data, serial, plain, paired, root, tower, cells, words, first):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp(root, features, tower, cells, cfg))
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128 or set(pilot["fits"]) != set(ARMS):
            raise ValueError("Missing pilot")
    path = out / ("first" if first else "all")
    path.mkdir(exist_ok=True)
    ref = read(root / height.STUDY / path.name / "done.json")
    n = 128 if first else 10000
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    anchors, bands = height.locate(paired, keys, n)
    x, state = reg.visual(features, tower, cells, "train", n)
    hist = root / "regional_fit" / path.name
    if (
        ref["n"] != n
        or ref["bands"] != bands
        or ref["anchors"] != anchors
        or len(ref["orders"]) != (2 if first else 18)
        or any(
            digest(hist / (k + ".npy")) != ref["state"][k]
            or not np.array_equal(v, np.load(hist / (k + ".npy"), allow_pickle=False))
            for k, v in state.items()
        )
    ):
        raise ValueError("Height, order or image drift")
    direct = list(map(len, vocab))
    m = read(hist / "done.json")
    if reg.compact([keys, vocab]) != reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Different structural options")
    parent = torch.tensor(m["parent"])
    width = m["width"]
    if sum(direct) != len(m["bank"]) or set(parent.tolist()) != set(range(sum(direct))):
        raise ValueError("Not a refinement")
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Declaration drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, sz, idx, labels, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if (
        sz != width
        or not torch.equal(idx, parent)
        or reg.compact(bank) != reg.compact(m["bank"])
        or stats != m["stats"]
        or not torch.equal(parent[labels["shuffled"]], y)
    ):
        raise ValueError("Changed shuffle")
    if not torch.equal(parent[labels["typed"]], y):
        raise ValueError("Wrong structure")
    obj = loss.Objective(keys, vocab, width, labels["typed"], parent)
    sizes = {
        "categories": len(obj.dist["joint"]),
        "panels": obj.size,
        "thresholds": obj.d,
        "stitches": int(obj.count.sum()),
    }
    if sizes["stitches"] != (3971 if first else 301662):
        raise ValueError("Stitch count drift")
    print(sizes, flush=True)
    t = descriptions(words, cfg, path.name, True)
    fits = {
        a: fit(
            path,
            a,
            width,
            bands,
            join(x, t if a == "aligned" else text.rotate(t)),
            obj,
            offsets,
            ref["orders"],
            h,
            ref,
        )
        for a in ARMS
    }
    record_json(
        path / "done.json",
        {
            "source": h,
            "n": n,
            "fits": fits,
            "bands": bands,
            "direct": direct,
            "orders": ref["orders"],
            "stats": stats,
            "sizes": sizes,
        },
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("words", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
