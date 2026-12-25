"""Predict ratios from generated garment-specific monotone curves without reference information."""

import argparse
from pathlib import Path

import torch
from draw_signed_feed import readouts

from experiments.structure import fit_garment_curve as fit

old = fit.old
src = fit.src
model = fit.model
STUDY = "predict_garment_curve"
ARCHIVE = "962fbe06bb0b0fceaa183c88626dbb10b5661226486eb6f407918b9cc1d7f25d"


ARMS = ("original", *fit.ARMS)


def decisions(item, points):
    commands = item["decisions"]["original"]
    result = {"original": commands}
    j = [i for i, v in enumerate(commands) if v]
    med = torch.tensor([item["median"][i][commands[i][1]] for i in j], dtype=torch.long)
    for k in fit.ARMS:
        out = commands.copy()
        if j:
            t = torch.tensor(points[k], dtype=torch.float32)
            if (
                t.shape != (len(j), 9)
                or not torch.isfinite(t).all()
                or (t.diff() < 0).any()
            ):
                raise ValueError("Invalid knots")
            if k != "edge" and not torch.equal(t, t[0].expand_as(t)):
                raise ValueError("Wrong sharing")
            z = fit.sample(t, med).clamp(0, 1)
            for i, q in zip(j, z.tolist(), strict=True):
                r = 1 / (1 - src.LOW - q * (src.HIGH - src.LOW))
                out[i] = ["gather", commands[i][1], min(3.0, max(1.1, r))]
        elif points[k]:
            raise ValueError("Unexpected estimates")
        result[k] = out
    return result


def predict(backbone, img, t, cls, reader, nets, item):
    commands = item["decisions"]["original"]
    j = [i for i, r in enumerate(commands) if r]
    points = {k: [] for k in fit.ARMS}

    def corrected(x):
        if j:
            side = torch.tensor([commands[i][1] for i in j])
            h = reader.layer[:-1](x)[j, side]
            owner = torch.zeros(len(j), dtype=torch.long)
            for k, net in nets.items():
                points[k] = net(k, h, img.float(), owner).tolist()
        return reader(x)

    rules, p, m = readouts(backbone, img, t, cls, {"curve": corrected})["curve"]
    if rules != commands or m != item["median"] or p != item["p"]:
        raise ValueError("Changed baseline")
    return {"points": points, "decisions": decisions(item, points)}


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
    backbone, x, cfg = fit.feed.backbone(features, data, serial, plain, "val")
    if (
        tag["small"]
        or tag["modules"]
        != [old.digest(Path(m.__file__)) for m in (fit.feed, src, old, fit.panel)]
        or tag["plan"] != model.signature(("anonymous_pattern", "train_pair_readout"))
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
        net = fit.Response()
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets[k] = net.eval()
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": tag["spec"],
        "archive": ARCHIVE,
        "plans": src.src.ARCHIVES["plans"],
        "helpers": model.signature(
            ("draw_signed_feed", "train_signed_feed", "train_stitch_vertex")
        ),
        "fit": old.digest(train / "done.json"),
        "paired": p["paired"],
        "modules": [old.digest(Path(m.__file__)) for m in (model, old, fit, src)],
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
            rows.append({"rank": i, "input": idx[name], **r})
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
