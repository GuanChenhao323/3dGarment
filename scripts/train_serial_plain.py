"""Train the image-conditioned serial generator without relation losses or relationship inputs."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from anonymous_model import Anonymous, reverse
from anonymous_pattern import FREE, PAD, START
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json
from torch.nn import functional as F
from train_anonymous import BATCH, SEED, batches, gather


class Plain(Anonymous):
    def __init__(self, dim):
        # Initialize the shared layers in exactly the same order, then drop the unused head.
        super().__init__(dim)
        del self.intent

    def forward(self, x, steps, lengths):
        image = self.image(x)
        t = steps[:, :, 0]
        indices = steps[:, :, 1:4]
        prior = F.pad(t[:, :-1], (1, 0), value=START)
        left, _ = self.forward_plan(self.features(image, prior, indices))
        actual = self.features(image, t, indices)
        right, _ = self.backward_plan(reverse(actual, lengths))
        h = self.fuse(
            torch.cat((left, reverse(right, lengths), actual[:, :, :80]), dim=-1)
        )
        values = self.drawing(F.pad(h, (0, 10)))
        return self.next_event(left), values[:, :, :4], values[:, :, 4:]

    def objective(self, x, steps, lengths, coords):
        logits, kind, values = self(x, steps, lengths)
        t = steps[:, :, 0]
        edge = t >= FREE
        nll = F.cross_entropy(logits.flatten(0, 1), t.flatten(), ignore_index=PAD)
        shape = F.cross_entropy(kind[edge], steps[:, :, 4][edge])
        delta = F.smooth_l1_loss(values[edge], coords[edge], beta=0.1, reduction="none")
        terms = torch.stack(
            (nll, shape, delta[:, :2].mean(), delta[:, 2:6].mean(), delta[:, 6:].mean())
        )
        return terms @ terms.new_tensor([1.0, 0.4, 1.5, 0.8, 0.6]), terms.detach()


def provenance(features, data, serial):
    m = read(data / "protocol.json")
    pilot = m["pilot"]
    a = read(serial / "protocol.json")
    expected = {
        "code": digest(Path(__file__).with_name("train_anonymous.py")),
        "model": digest(Path(__file__).with_name("anonymous_model.py")),
        "data": digest(data / "protocol.json"),
        "seed": SEED,
        "epochs": 6 if pilot else 18,
        "batch": BATCH,
        "torch": str(torch.__version__),
    }
    if (
        m["features"] != digest(features / "protocol.json")
        or m["blocks"]
        != [
            digest(f.with_suffix(".json"))
            for s, n in (
                ("train", 128 if pilot else 10000),
                ("val", 128 if pilot else 500),
            )
            for _, f in parts(features, s, n)
        ]
        or m["code"] != digest(Path(__file__).with_name("prepare_anonymous.py"))
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in m["sources"].items()
        )
        or any(a[k] != v for k, v in expected.items())
    ):
        raise ValueError("Mismatched shared inputs")
    orders = None
    for name in ("geometry", "program"):
        proof = read(serial / name / "done.json")
        if (
            proof["config"] != digest(serial / "protocol.json")
            or proof["arm"] != name
            or len(proof["orders"]) != a["epochs"]
            or (orders is not None and orders != proof["orders"])
        ):
            raise ValueError("Unpaired control")
        orders = proof["orders"]
    return {
        "code": digest(Path(__file__)),
        "paired": m["paired"],
        "pilot": pilot,
        "source": digest(serial / "protocol.json"),
        "orders": orders,
        "images": a["images"],
        "inputs": expected,
    }


def run(features, data, serial, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = provenance(features, data, serial)
    if (
        digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Training shapes changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        shapes = tuple(f[k] for k in ("steps", "values", "offsets"))
    x = torch.from_numpy(load(features, "train", cfg["pilot"]))
    mean, std = x.mean(0), x.std(0).clamp_min(0.01)
    x = ((x - mean) / std).clamp(-5, 5)
    if (
        len(x) != (128 if cfg["pilot"] else 10000)
        or len(x) + 1 != len(shapes[-1])
        or hashlib.sha256(x.numpy().tobytes()).hexdigest() != cfg["images"]
    ):
        raise ValueError("Different training images")
    # No auxiliary labels are loaded. The zero-width array only satisfies the shared padding API.
    empty = np.empty((len(shapes[0]), 0), np.float32)
    torch.manual_seed(SEED)
    model = Plain(x.shape[1])
    epochs = cfg["inputs"]["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", cfg)
    proof = digest(out / "protocol.json")
    last = out / "last.pt"
    done = out / "done.json"
    ck = out / "final.pt"
    if done.exists():
        result = read(done)
        if (
            result["weights"] != digest(ck)
            or result["source"] != proof
            or len(result["history"]) != epochs
        ):
            raise ValueError("Changed fit")
        return
    hist = []
    elapsed = []
    if last.exists():
        prev = torch.load(last, map_location="cpu", weights_only=True)
        if prev["source"] != proof:
            raise ValueError("Checkpoint mismatch")
        model.load_state_dict(prev["net"])
        opt.load_state_dict(prev["opt"])
        sched.load_state_dict(prev["lr"])
        torch.set_rng_state(prev["rng"])
        hist, elapsed = prev["history"], prev["elapsed"]
    for epoch in range(len(hist), epochs):
        start = time.monotonic()
        chunks = batches(shapes[-1], epoch)
        order = np.concatenate(chunks)
        if (
            not np.array_equal(np.sort(order), np.arange(len(x)))
            or hashlib.sha256(order.tobytes()).hexdigest() != cfg["orders"][epoch]
        ):
            raise ValueError("Batch order changed")
        totals = np.zeros(5)
        model.train()
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            loss, terms = model.objective(x[idx], *gather(shapes, empty, idx)[:3])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            totals += terms.numpy() * len(idx)
        sched.step()
        hist.append((totals / len(x)).tolist())
        elapsed.append(time.monotonic() - start)
        tmp = out / "writing.pt"
        try:
            torch.save(
                {
                    "source": proof,
                    "net": model.state_dict(),
                    "opt": opt.state_dict(),
                    "lr": sched.state_dict(),
                    "rng": torch.get_rng_state(),
                    "history": hist,
                    "elapsed": elapsed,
                },
                tmp,
            )
            tmp.replace(last)
        finally:
            tmp.unlink(missing_ok=True)
        print(
            epoch + 1, round(elapsed[-1], 2), np.round(hist[-1], 4).tolist(), flush=True
        )
    torch.save({"net": model.state_dict(), "mean": mean, "std": std}, ck)
    record_json(
        done,
        {
            "source": proof,
            "weights": digest(ck),
            "history": hist,
            "elapsed": elapsed,
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )
    print("complete", len(x), epochs, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
