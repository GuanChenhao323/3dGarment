"""Local action mixtures at inference with frozen image encoders and panel prefixes."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch
from anonymous_model import legal
from anonymous_pattern import END, LIMIT, NEXT, PAD, START, advance
from mate_image_features import load
from predict_anonymous import models_and_data, propose
from predict_stitch_program import digest, read, record_json
from torch.nn.functional import normalize

K = 32
MIN = 3
MIX = 0.25


def library(steps, offsets):
    """Index by sample and panel ordinal. No target-neighbour global prefix matching."""
    result = []
    for i, j in itertools.pairwise(offsets):
        a = steps[i:j]
        start = 0
        panels = []
        for stop in np.flatnonzero((a[:, 0] == NEXT) | (a[:, 0] == END)):
            panels.append(
                (
                    bytes(map(int, a[start : stop + 1, 0])),
                    bytes(map(int, a[start : stop + 1, 3])),
                )
            )
            start = stop + 1
        if start != len(a) or a[-1, 0] != END:
            raise ValueError("Broken training sample")
        result.append(panels)
    return result


def choose(scores, allow, state, path, neighbours):
    panel, edge, live, _ = state
    prefix = bytes(path[len(path) - edge :])
    votes = []
    for sample in neighbours:
        if panel >= len(sample):
            continue
        actions, counts = sample[panel]
        if (
            len(actions) > edge
            and counts[edge] == live
            and actions.startswith(prefix)
            and allow[actions[edge]]
        ):
            votes.append(actions[edge])
    base = np.where(allow, scores, -np.inf)
    old = int(base.argmax())
    if len(votes) < MIN:
        return old, False, False
    p = np.exp(base - base[old])
    p /= p.sum()
    q = np.bincount(votes, minlength=len(base)) / len(votes)
    token = int(((1 - MIX) * p + MIX * q).argmax())
    return token, True, token != old


class Ballot:
    def __init__(self, net, voters):
        self.net = net
        self.voters = voters

    def __call__(self, *args):
        return self.net(*args)

    def propose(self, x, constrained):
        if not constrained or self.net.training:
            raise ValueError("Expected masked inference")
        net = self.net
        image = net.image(x)
        prev = torch.full((len(x), 1), START, dtype=torch.long)
        states = [(0, 0, 0, 0)] * len(x)
        records = [
            {"actions": [], "status": "limit", "eligible": 0, "changed": 0}
            for _ in states
        ]
        memory = None
        for _ in range(LIMIT):
            pos = torch.tensor([s[:3] if s else (0, 0, 0) for s in states])
            h, memory = net.forward_plan(
                net.features(image, prev, pos[:, None, :]), memory
            )
            scores = net.next_event(h[:, 0, :]).numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Invalid logits")
            chosen = []
            for i, s in enumerate(states):
                if s is None:
                    chosen.append(PAD)
                    continue
                r = records[i]
                t, used, changed = choose(
                    scores[i], legal(s), s, r["actions"], self.voters[i]
                )
                chosen.append(t)
                states[i] = advance(s, t)
                r["eligible"] += int(used)
                r["changed"] += int(changed)
                r["actions"].append(t)
                if states[i] is None:
                    r["status"] = "ok"
            if not any(states):
                break
            prev = torch.tensor(chosen)[:, None]
        return records


@torch.no_grad()
def run(features, data, fit, pred, out, pilot):
    torch.set_num_threads(1)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    models, images, proofs = models_and_data(features, data, fit)
    cfg = read(pred / "protocol.json")
    if (
        cfg["pilot"]
        or cfg["training"] != proofs
        or cfg["model"] != digest(fit / "protocol.json")
        or cfg["data"] != digest(data / "protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("predict_anonymous.py"))
        or any(digest(pred / k) != v for k, v in cfg["files"].items())
    ):
        raise ValueError("Changed baseline")
    path = data / "shapes.npz"
    if digest(path) != read(data / "protocol.json")["files"]["shapes.npz"]:
        raise ValueError("Changed training labels")
    with np.load(path, allow_pickle=False) as arr:
        lib = library(arr["steps"], arr["offsets"])
    x = torch.from_numpy(load(features, "train", False))
    if len(x) != len(lib) or len(lib) != 10000 or len(images) != 500:
        raise ValueError("Wrong split")
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    n = 8 if pilot else 500
    for arm, model in models.items():
        state = torch.load(
            fit / arm / "final.pt", map_location="cpu", weights_only=True
        )
        train = ((x - state["mean"]) / state["std"]).clamp(-5, 5)
        if (
            hashlib.sha256(train.numpy().tobytes()).hexdigest()
            != read(fit / "protocol.json")["images"]
        ):
            raise ValueError("Image order")
        cosine = normalize(model.image(images)) @ normalize(model.image(train)).T
        top = cosine.argsort(dim=1, descending=True, stable=True)[:, :K]
        saved = read(pred / arm / "legal" / "actions.json")
        for mode in ("check", "aligned", "shifted"):
            idx = top.roll(int(mode == "shifted"), 0)[:n].tolist()
            voters = [[] if mode == "check" else [lib[k] for k in ids] for ids in idx]
            cast = Ballot(model, voters)
            if mode == "check":
                replay = cast.propose(images[:n], True)
                if any(
                    r["actions"] != s["actions"] or r["status"] != s["status"]
                    for r, s in zip(replay, saved[:n], strict=True)
                ):
                    raise ValueError("Baseline replay")
                continue
            actions, draw, labels = propose(
                {**models, arm: cast}, images[:n], arm, True
            )
            for i, r in enumerate(actions):
                r["train_indices"] = idx[i]
            for k, v in (("actions", actions), ("draw", draw), ("rules", labels)):
                name = f"{arm}_{mode}_{k}.json"
                record_json(out / name, v)
                files[name] = digest(out / name)
            print(
                arm, mode, len(draw), sum(r["changed"] > 0 for r in actions), flush=True
            )
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "pilot": pilot,
            "k": K,
            "min": MIN,
            "mix": MIX,
            "source": digest(pred / "protocol.json"),
            "files": files,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "pred", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
