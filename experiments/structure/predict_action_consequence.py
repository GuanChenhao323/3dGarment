"""Decode intervention logits on the same generated edges as S224."""

import argparse
from pathlib import Path

import torch
from draw_signed_feed import readouts

from experiments.structure import fit_action_consequence as fit
from experiments.structure import predict_paired_roles as reference

old = fit.old
src = fit.src
model = fit.model
STUDY = "predict_action_consequence"
ARCHIVE = reference.ARCHIVE
BASE = "f29f7ffe125b9e91cfbe9d9fd60a67d78ea5fb3a4d24fd865155e31de6bc26fa"


def decisions(item, scores):
    original = item["decisions"]["original"]
    if set(scores) != set(fit.ARMS):
        raise ValueError("Incomplete policies")
    commands = {"original": original}
    for k, v in scores.items():
        z = torch.tensor(v, dtype=torch.float32)
        if z.shape != (len(original), 3) or not torch.isfinite(z).all():
            raise ValueError("Invalid role scores")
        median = item["median"]
        # Decode through the same fraction grid, including the unselected donor.
        rules = []
        for j, role in enumerate(z.argmax(1).tolist()):
            if role == 0:
                rules.append(0)
            else:
                side = role - 1
                m = median[j][side]
                r = 1 / (1 - src.LOW - m * (src.HIGH - src.LOW) / (src.K - 1))
                rules.append(["gather", side, min(3.0, max(1.1, r))])
        commands[k] = rules
    return commands


def predict(backbone, img, t, cls, reader, nets, item):
    scores = {}

    def corrected(x):
        base, bins = reader(x)
        h = reader.layer[:-1](x)
        owner = torch.zeros(len(x), dtype=torch.long)
        for k, net in nets.items():
            scores[k] = net(h, base, img.float(), owner).tolist()
        return base, bins

    rules, p, median = readouts(backbone, img, t, cls, {"corrected": corrected})[
        "corrected"
    ]
    if (
        rules != item["decisions"]["original"]
        or median != item["median"]
        or p != item["p"]
    ):
        raise ValueError("Changed base prediction")
    return {"scores": scores, "decisions": decisions(item, scores)}


@torch.no_grad()
def run(features, data, serial, plain, relations, trained, root, paired, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = root / fit.STUDY / "full"
    tag = old.read(train / "protocol.json")
    done = old.read(train / "done.json")
    folder = root / src.STUDY
    p = old.read(folder / "protocol.json")
    idx = old.bind(folder, ARCHIVE)
    baseline = root / reference.STUDY
    ce_index = old.bind(baseline, BASE)
    backbone, x, cfg = fit.feed.backbone(features, data, serial, plain, "val")
    if (
        tag["small"]
        or done["source"] != old.digest(train / "protocol.json")
        or tag["code"] != old.digest(Path(fit.__file__))
        or tag["spec"] != old.digest(fit.SPEC)
        or old.digest(Path(src.__file__)) != p["code"]
        or tag["paired"] != p["paired"]
        or cfg["paired"] != p["paired"]
        or old.digest(paired / "paired.json") != p["paired"]
        or tag["weights"] != [p["weights"][j] for j in (0, 1, 4)]
        or x.shape != (500, 1440)
    ):
        raise ValueError("Wrong model or cohort")
    if tag["weights"] != [
        old.digest(path / "done.json") for path in (plain, relations, trained)
    ]:
        raise ValueError("Changed inputs")
    cls = fit.feed.heads(relations, plain, cfg)
    reader = fit.feed.load(trained, cfg, plain, relations)["separate"]
    plans = root / "plans"
    plan_index = old.bind(plans, src.src.ARCHIVES["plans"])
    nets = {}
    for k in fit.ARMS:
        f = train / (k + ".pt")
        if old.digest(f) != done["weights"][k]:
            raise ValueError("Changed weights")
        net = fit.Correction()
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets[k] = net.eval()
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": tag["spec"],
        "archive": ARCHIVE,
        "control": BASE,
        "plans": src.src.ARCHIVES["plans"],
        "helpers": model.signature(
            ("draw_signed_feed", "train_signed_feed", "train_stitch_vertex")
        ),
        "fit": old.digest(train / "done.json"),
        "paired": p["paired"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (model, old, fit, src, reference, fit.paired)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            item = old.checked(folder, idx, i)
            name = f"case_{i:03d}.json"
            if item["input"][0] != plan_index[name]:
                raise ValueError("Plan drift")
            t = old.checked(plans, plan_index, i)["plans"]["joint"]["actions"]
            r = predict(backbone, x[i - 1 : i], t, cls, reader, nets, item)
            ce = old.checked(baseline, ce_index, i)
            if (
                ce["input"] != idx[name]
                or r["scores"]["ce"] != ce["scores"]["ce"]
                or r["decisions"]["ce"] != ce["decisions"]["ce"]
            ):
                raise ValueError("S224 changed")
            rows.append({"rank": i, "input": [idx[name], ce_index[name]], **r})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "trained",
        "root",
        "paired",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
