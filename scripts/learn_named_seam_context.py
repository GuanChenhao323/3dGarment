"""Measure the contribution of panel and edge identifiers to learned geometry-only intent."""

import argparse
import hashlib
import json
import os
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from calibrate_seam_residuals import relations
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_panel_seam_context import Example, SeamNet, encode, pack
from prepare_recovered_drapes import record_json
from torch import nn
from train_paired_seam_invariance import supervised

from sewable.core.constraints import GATHER_MIN


def identified(obj, vocab, training, labels=None):
    ex = encode(obj, labels)
    codes = []
    for stitch in obj["stitches"]:
        row = []
        for name, idx in stitch[:2]:
            if training and name not in vocab:
                vocab[name] = len(vocab) + 1
            row.append([vocab.get(name, 0), 1 + idx if 0 <= idx < 255 else 0])
        codes.append(row)
    x = torch.cat(
        [ex.x, torch.tensor(codes, dtype=torch.float32).reshape(-1, 2, 2)], dim=2
    )
    return Example(x, ex.panel, ex.n_panels, ex.label, ex.quantity)


class IdentifierModel(nn.Module):
    def __init__(self, mode, n_names):
        super().__init__()
        self.mode = mode
        self.name = nn.Embedding(n_names + 1, 8, padding_idx=0)
        self.index = nn.Embedding(256, 8, padding_idx=0)
        self.core = SeamNet(True)
        self.core.embed[0] = nn.Linear(30, 48)

    def forward(self, ex):
        names, edges = ex.x[:, :, 14:].long().unbind(2)
        if self.mode == "anonymous":
            names = torch.zeros_like(names)
        if self.mode != "named_edges":
            edges = torch.zeros_like(edges)
        x = torch.cat([ex.x[:, :, :14], self.name(names), self.index(edges)], dim=2)
        return self.core(Example(x, ex.panel, ex.n_panels, ex.label, ex.quantity))


def train(examples, model):
    rng = np.random.default_rng(0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    for epoch in range(5):
        ids = rng.permutation(len(examples))
        losses = []
        for start in range(0, len(ids), 24):
            batch = pack([examples[i] for i in ids[start : start + 24]])
            if not (batch.label != -100).any():
                continue
            scores, values = model(batch)
            loss = supervised(scores, values, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print(model.mode, epoch + 1, history[-1], flush=True)
    return history


@torch.no_grad()
def predict(model, obj, vocab):
    scores, values = model(identified(obj, vocab, False))
    out = []
    for stitch, k, v in zip(
        obj["stitches"], scores.argmax(1).tolist(), values.tolist(), strict=True
    ):
        if not k:
            out.append(["seam_equal", *stitch[:2]])
        else:
            a, b = stitch[:2] if k % 2 else stitch[:2][::-1]
            value = v[k - 1] if k < 3 else max(1 + GATHER_MIN, float(np.exp(v[k - 1])))
            out.append(["ease" if k < 3 else "gather", a, b, round(value, 4)])
    return out


def run(a):
    torch.set_num_threads(1)
    ids = set(json.loads(a.roster.read_text())["ids"])
    views = {name: selected_rows(path, None, ids) for name, path in a.view}
    excluded = {r["design_id"] for rows in views.values() for r in rows.values()}
    if len(ids) != 500 or any(
        r["split"] != "val" for rows in views.values() for r in rows.values()
    ):
        raise ValueError("Expected the registered validation cohort")
    examples, vocab, seen = [], {}, set()
    digest = hashlib.sha256()
    with a.train.open("rb") as f:
        for line in islice(f, a.limit):
            r = json.loads(line)
            if r["split"] != "train" or r["design_id"] in excluded:
                raise ValueError("Overlapping training and evaluation designs")
            seen.add(r["design_id"])
            digest.update(line)
            examples.append(
                identified(
                    json.loads(r["geometry_text"]),
                    vocab,
                    True,
                    relations(r["messages"][-1]["content"][0]["text"]),
                )
            )
    if len(examples) != a.limit:
        raise ValueError("Incomplete training sample")
    a.out.mkdir(exist_ok=True, parents=True)
    d = Path(__file__).parent
    code = [
        hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (
            Path(__file__),
            d / "learn_panel_seam_context.py",
            d / "train_paired_seam_invariance.py",
        )
    ]
    for mode in ("anonymous", "named_panels", "named_edges"):
        torch.manual_seed(0)
        net = IdentifierModel(mode, len(vocab))
        path = a.out / f"{mode}.pt"
        proto = {
            "mode": mode,
            "source": code,
            "train": digest.hexdigest(),
            "vocabulary": vocab,
            "seed": 0,
            "training_rows": len(examples),
            "designs": len(seen),
            "torch": str(torch.__version__),
        }
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["protocol"] != proto:
                raise ValueError("Incompatible named-geometry checkpoint")
            net.load_state_dict(state["weights"])
            hist = state["loss"]
        else:
            hist = train(examples, net)
            with NamedTemporaryFile(dir=a.out, delete=False) as temp:
                tmp = Path(temp.name)
            try:
                torch.save(
                    {"protocol": proto, "weights": net.state_dict(), "loss": hist}, tmp
                )
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        net.eval()
        record_json(a.out / f"{mode}_fit.json", {**proto, "loss": hist})
        for name, rows in views.items():
            lines = []
            for gid, r in rows.items():
                cs = predict(net, json.loads(r["geometry_text"]), vocab)
                lines.append(
                    json.dumps({"id": gid, "text": json.dumps({"constraints": cs})})
                    + "\n"
                )
            f = a.out / f"{name}_{mode}.jsonl"
            content = "".join(lines).encode()
            if f.exists() and f.read_bytes() != content:
                raise ValueError("Named-geometry prediction differs")
            if not f.exists():
                f.write_bytes(content)
            record_json(a.out / f"{name}_{mode}_input.json", view_identity(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "roster", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--limit", type=int, default=211374)
    p.add_argument("--view", nargs=2, action="append", required=True)
    run(p.parse_args())
