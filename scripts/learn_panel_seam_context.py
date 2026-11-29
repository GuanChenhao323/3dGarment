"""Predict directed sewing relations from anonymous local geometry and sewn-panel context."""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from itertools import islice
from math import exp, hypot, log
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from prepare_recovered_drapes import record_json
from torch import nn
from torch.nn import functional as F

from sewable.core.constraints import GATHER_MIN


@dataclass
class Example:
    x: torch.Tensor
    panel: torch.Tensor
    n_panels: int
    label: torch.Tensor
    quantity: torch.Tensor


def encode(obj, labels=None):
    """Use names only to resolve input incidences. Edge numbers never enter the network."""
    lookup = {}
    for idx, p in enumerate(obj["panels"]):
        pts = p["verts"]
        xmin, ymin = map(min, zip(*pts, strict=True))
        xmax, ymax = map(max, zip(*pts, strict=True))
        w, h = max(1, xmax - xmin), max(1, ymax - ymin)
        ep = p.get("ep", [(i, (i + 1) % len(pts)) for i in range(len(pts))])
        for j, ((u, v), curve) in enumerate(zip(ep, p["edges"], strict=True)):
            (x, y), (xx, yy) = pts[u], pts[v]
            chord = hypot(x - xx, y - yy)
            local = [
                log(max(chord, 0.1)) / 5,
                abs(x - xx) / max(chord, 0.1),
                (x + xx - 2 * xmin) / (2 * w),
                (y + yy - 2 * ymin) / (2 * h),
                log(w) / 5,
                log(h) / 5,
                log(len(ep)) / 3,
                *(float(curve[0] == kind) for kind in ("line", "quad", "cubic", "arc")),
            ]
            lookup[p["name"], j] = (idx, local)
    features, panels, types, amounts = [], [], [], []
    for left, right, _, la, lb in obj["stitches"]:
        a, b = tuple(left), tuple(right)
        row, ids = [], []
        for edge, length, other in ((a, la, lb), (b, lb, la)):
            i, local = lookup[edge]
            row.append(
                [
                    log(max(length, 0.1) / max(other, 0.1)),
                    log(max(length, 0.1)) / 5,
                    float(a[0] == b[0]),
                    *local,
                ]
            )
            ids.append(i)
        features.append(row)
        panels.append(ids)
        cs = labels.get(pair(a, b), []) if labels is not None else []
        tag, amount = -100, 0.0
        if len(cs) == 1:
            c = cs[0]
            if c[0] == "seam_equal":
                tag = 0
            elif c[0] in ("ease", "gather"):
                tag = (1 if c[0] == "ease" else 3) + int(tuple(c[1]) == b)
                amount = float(c[3]) if tag < 3 else log(float(c[3]))
        types.append(tag)
        amounts.append(amount)
    return Example(
        torch.tensor(features, dtype=torch.float32).reshape(-1, 2, 14),
        torch.tensor(panels, dtype=torch.long).reshape(-1, 2),
        len(obj["panels"]),
        torch.tensor(types, dtype=torch.long),
        torch.tensor(amounts, dtype=torch.float32),
    )


def pack(examples):
    offset = 0
    panels = []
    for e in examples:
        panels.append(e.panel + offset)
        offset += e.n_panels
    return Example(
        torch.cat([e.x for e in examples]),
        torch.cat(panels),
        offset,
        torch.cat([e.label for e in examples]),
        torch.cat([e.quantity for e in examples]),
    )


class SeamNet(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.context = context
        self.embed = nn.Sequential(
            nn.Linear(14, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU()
        )
        self.update = nn.ModuleList(
            nn.Sequential(nn.Linear(144, 48), nn.SiLU()) for _ in range(2)
        )
        self.readout = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 5))

    def forward(self, ex):
        h = self.embed(ex.x)
        for step in self.update:
            if self.context:
                ids = ex.panel.flatten()
                total = h.new_zeros((ex.n_panels, h.shape[-1])).index_add_(
                    0, ids, h.flatten(0, 1)
                )
                sizes = torch.bincount(ids, minlength=ex.n_panels).clamp_min(1)
                pooled = (total / sizes.unsqueeze(1))[ex.panel]
            else:
                pooled = h
            h = h + step(torch.cat((h, h.flip([1]), pooled), dim=-1))
        z = self.readout(torch.cat((h, h.flip([1])), dim=-1))
        logits = torch.cat(
            (z[:, :, 0].mean(dim=1, keepdim=True), z[:, :, 1], z[:, :, 2]), dim=1
        )
        ease = 0.5 * torch.sigmoid(z[:, :, 3])
        log_gather = ex.x[:, :, 0] + z[:, :, 4]
        return logits, torch.cat((ease, log_gather), dim=1)


def fit(examples, use_context):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = SeamNet(use_context)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    history = []
    for epoch in range(5):
        perm = rng.permutation(len(examples))
        losses = []
        for start in range(0, len(perm), 24):
            batch = pack([examples[i] for i in perm[start : start + 24]])
            logits, values = net(batch)
            valid = batch.label != -100
            if not valid.any():
                continue
            loss = F.cross_entropy(logits[valid], batch.label[valid])
            directed = batch.label > 0
            if directed.any():
                prediction = (
                    values[directed]
                    .gather(1, (batch.label[directed] - 1).unsqueeze(1))
                    .squeeze(1)
                )
                loss = loss + 4 * F.smooth_l1_loss(
                    prediction, batch.quantity[directed], beta=0.02
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print(
            "context", use_context, "epoch", epoch + 1, "loss", history[-1], flush=True
        )
    return net.eval(), history


def predict(net, obj):
    if not obj["stitches"]:
        return []
    with torch.no_grad():
        scores, quantities = net(encode(obj))
    out = []
    for s, tag, values in zip(
        obj["stitches"], scores.argmax(1).tolist(), quantities.tolist(), strict=True
    ):
        if tag == 0:
            out.append(["seam_equal", *s[:2]])
        else:
            a, b = s[:2] if tag % 2 else s[:2][::-1]
            amount = values[tag - 1]
            name = "ease" if tag < 3 else "gather"
            if name == "gather":
                amount = max(1 + GATHER_MIN, exp(amount))
            out.append([name, a, b, round(amount, 4)])
    return out


def run(a):
    torch.set_num_threads(1)
    roster = set(json.loads(a.roster.read_text())["ids"])
    views = {name: selected_rows(path, None, roster) for name, path in a.view}
    if len(roster) != 500 or any(
        r["split"] != "val" for rows in views.values() for r in rows.values()
    ):
        raise ValueError("Expected registered validation cohort")
    excluded = {r["design_id"] for rows in views.values() for r in rows.values()}
    examples, designs = [], set()
    fingerprint = hashlib.sha256()
    with a.train.open("rb") as f:
        for line in islice(f, a.train_limit):
            r = json.loads(line)
            if r["split"] != "train" or r["design_id"] in excluded:
                raise ValueError("Overlapping fit and evaluation")
            fingerprint.update(line)
            designs.add(r["design_id"])
            examples.append(
                encode(
                    json.loads(r["geometry_text"]),
                    relations(r["messages"][-1]["content"][0]["text"]),
                )
            )
    if len(examples) != a.train_limit:
        raise ValueError("Incomplete training window")
    a.out.mkdir(exist_ok=True, parents=True)
    for mode in ("local", "panel"):
        protocol = {
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "training": fingerprint.hexdigest(),
            "mode": mode,
            "seed": 0,
        }
        checkpoint = a.out / f"{mode}.pt"
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["protocol"] != protocol:
                raise ValueError("Checkpoint uses a different training protocol")
            net = SeamNet(mode == "panel").eval()
            net.load_state_dict(saved["weights"])
            history = saved["loss"]
        else:
            net, history = fit(examples, mode == "panel")
            with NamedTemporaryFile(dir=a.out, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                torch.save(
                    {
                        "weights": net.state_dict(),
                        "protocol": protocol,
                        "loss": history,
                    },
                    temp,
                )
                os.replace(temp, checkpoint)
            finally:
                temp.unlink(missing_ok=True)
        record_json(
            a.out / f"{mode}_fit.json",
            {
                "loss": history,
                "training_sha256": fingerprint.hexdigest(),
                "training_rows": len(examples),
                "distinct_designs": len(designs),
                "seed": 0,
                "torch": str(torch.__version__),
            },
        )
        for name, rows in views.items():
            path = a.out / f"{name}_{mode}.jsonl"
            lines = []
            for gid, r in rows.items():
                cs = predict(net, json.loads(r["geometry_text"]))
                lines.append(
                    json.dumps({"id": gid, "text": json.dumps({"constraints": cs})})
                    + "\n"
                )
            content = "".join(lines).encode()
            if path.exists() and path.read_bytes() != content:
                raise ValueError("Existing prediction differs")
            if not path.exists():
                path.write_bytes(content)
            record_json(a.out / f"{name}_{mode}_input.json", view_identity(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "roster", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--view", nargs=2, action="append", required=True)
    p.add_argument("--train-limit", type=int, default=16000)
    run(p.parse_args())
