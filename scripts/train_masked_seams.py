"""Train swap-equivariant role predictors on rooted pairs of sewing boundaries."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from fit_contour_amounts import TRAIN
from fit_stitch_address_table import config
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from probe_mate_length import curve
from seam_fragments import signature
from torch import nn

from sewable.gen.train import target_of

SPEC = Path("docs/masked-seam-context.md")
MODELS = ("context", "visible", "structure", "measured")
SWAP = [0, 2, 1, 4, 3]
SEED = 1212
KINDS = ("line", "quadratic", "cubic", "arc")
# 5 structural fields per side, 10 fields and two lengths per position
WIDTH = 5 + 7 * 12


def feature_bank(obj):
    panels = {p["name"]: p for p in obj["panels"]}
    sizes = {k: len(v["edges"]) for k, v in panels.items()}
    if len(panels) != len(obj["panels"]):
        raise ValueError("Repeated panel")
    edge = {(k, i): curve(v, i) for k, v in panels.items() for i in range(sizes[k])}
    lengths = {k: float(e.length()) for k, e in edge.items()}
    if any(not (math.isfinite(x) and x >= 0) for x in lengths.values()):
        raise ValueError("Invalid length")
    kind = {k: KINDS.index(e.kind) for k, e in edge.items()}
    pairs = [(tuple(a), tuple(b), int(f)) for a, b, f in obj["stitches"]]
    mates = {}
    degree = Counter()
    multi = Counter()
    for a, b, f in pairs:
        if a == b or a in mates or b in mates or a not in edge or b not in edge:
            raise ValueError("Malformed stitching")
        mates[a] = (b, f)
        mates[b] = (a, f)
        degree.update((a[0], b[0]))
        multi[tuple(sorted((a[0], b[0])))] += 1
    return sizes, lengths, kind, pairs, mates, degree, multi


def features(bank):
    sizes, lengths, kind, pairs, mates, degree, multi = bank
    x = np.zeros((len(pairs), 2, WIDTH), np.float32)
    mask = np.zeros((len(pairs), 2, 14), bool)
    logs = {k: math.log1p(v) / 5 for k, v in lengths.items()}
    for i, (a, b, f) in enumerate(pairs):
        for side, ((name, at), (partner, _)) in enumerate(((a, b), (b, a))):
            n = sizes[name]
            x[i, side, :5] = (
                n / 12,
                degree[name] / 12,
                multi[tuple(sorted((name, partner)))] / 4,
                f,
                name == partner,
            )
            for h, r in enumerate(range(-3, 4)):
                key = name, (at + r) % n
                y = 5 + h * 10
                x[i, side, y + kind[key]] = 1
                mate, flip = mates.get(key, (None, 0))
                if mate is not None:
                    p = mate[0]
                    x[i, side, y + 4 : y + 10] = (
                        1,
                        flip,
                        p == name,
                        p == partner,
                        sizes[p] / 12,
                        degree[p] / 12,
                    )
                for j, v in enumerate((key, mate)):
                    if v is not None:
                        x[i, side, WIDTH - 14 + 2 * h + j] = logs[v]
                        mask[i, side, 2 * h + j] = v in (a, b)
    return x, mask


def hide(x, mask, k):
    if k not in MODELS:
        raise ValueError("Unknown view")
    out = x.clone()
    if k == "structure":
        out[:, :, -14:] = 0.0
    elif k != "visible":
        out[:, :, -14:].masked_fill_(mask, 0.0)
    return out


def measured(bank):
    _, lengths, _, pairs, *_ = bank

    def label(x, y):
        if abs(x - y) <= 1:
            return 0
        return (
            1
            + int(x < y)
            + 2 * int(abs(math.log(max(x, 0.1) / max(y, 0.1))) >= math.log(1.1))
        )

    return [label(lengths[a], lengths[b]) for a, b, _ in pairs]


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * WIDTH, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 5),
        )

    def forward(self, x):
        a, b = self.mlp(torch.cat([x, x.flip(1)], dim=0).flatten(1)).chunk(2)
        return 0.5 * (a + b[:, SWAP])


def decisions(logits):
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid scores")
    top = logits.max(1, keepdim=True).values == logits
    unresolved = (top[:, 1] & top[:, 2]) | (top[:, 3] & top[:, 4])
    return logits.argmax(1).masked_fill(unresolved, 0)


def dataset(data, n):
    xs, ms, ys, zs = [], [], [], []
    for i, row in enumerate(records(data / "program.train.jsonl")):
        if i == n:
            break
        if row["split"] != "train":
            raise ValueError("Outside train")
        obj = json.loads(target_of(row))
        labels = obj.pop("relations")
        bank = feature_bank(obj)
        x, m = features(bank)
        if len(labels) != len(x):
            raise ValueError("Wrong labels")
        xs.append(x)
        ms.append(m)
        ys.extend(declaration(c)[0] for c in labels)
        zs.extend(measured(bank))
        if (i + 1) % 2500 == 0:
            print("patterns", i + 1, flush=True)
    if len(xs) != n or n == 10000 and len(ys) != 301662:
        raise ValueError("Wrong population")
    return (
        torch.from_numpy(np.concatenate(xs)),
        torch.from_numpy(np.concatenate(ms)),
        torch.tensor(ys),
        torch.tensor(zs),
    )


def protocol(data):
    source = config(data)
    if source["paired"] != TRAIN:
        raise ValueError("Changed rows")
    return {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "source": source,
        "spec": digest(SPEC),
        "helpers": signature(
            (
                "fit_stitch_address_table",
                "fit_contour_amounts",
                "probe_mate_length",
                "prepare_anonymous",
            )
        ),
        "torch": str(torch.__version__),
        "seed": SEED,
        "width": WIDTH,
        "batch": 2048,
    }


def train(data, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / "masked_seam_fit"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private study required")
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", protocol(data))
    seal = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != seal:
        raise ValueError("Missing pilot")
    path = out / ("first" if first else "all")
    n, epochs = (128, 2) if first else (10000, 12)
    x, m, roles, lengths = dataset(data, n)
    print("seams", len(x), flush=True)
    path.mkdir()
    fits = {}
    for k in MODELS:
        torch.manual_seed(SEED)
        model = Reader()
        y = lengths if k == "measured" else roles
        a = hide(x, m, k)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
        rng = torch.Generator().manual_seed(SEED)
        hist = []
        for e in range(epochs):
            loss = 0.0
            correct = 0
            for ids in torch.randperm(len(a), generator=rng).split(2048):
                opt.zero_grad(set_to_none=True)
                z = model(a[ids])
                l = nn.functional.cross_entropy(z, y[ids])
                l.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                loss += l.item() * len(ids)
                correct += int((decisions(z.detach()) == y[ids]).sum())
            sched.step()
            hist.append([loss / len(y), correct])
            if e + 1 in (2, epochs):
                print(k, e + 1, hist[-1], flush=True)
        file = path / (k + ".pt")
        torch.save(model.state_dict(), file)
        fits[k] = {"digest": digest(file), "history": hist}
        del a
    record_json(
        path / "done.json",
        {
            "source": seal,
            "n": n,
            "epochs": epochs,
            "models": fits,
            "procedure": torch.bincount(roles, minlength=5).tolist(),
            "measured": torch.bincount(lengths, minlength=5).tolist(),
            "different": int((roles != lengths).sum()),
        },
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
