"""Predict ratios from generated panel groups without reference information."""

import argparse
from pathlib import Path

import torch
from draw_signed_feed import readouts

from experiments.structure import fit_panel_amounts as fit

old = fit.old
src = fit.src
model = fit.model
STUDY = "predict_panel_amounts"
ARCHIVE = "962fbe06bb0b0fceaa183c88626dbb10b5661226486eb6f407918b9cc1d7f25d"


ARMS = ("original", "edge", "post", "panel")


def decisions(commands, indices):
    j = [i for i, c in enumerate(commands) if c]
    result = {"original": commands}
    for k in ARMS[1:]:
        out = commands.copy()
        for i, q in zip(j, indices[k], strict=True):
            if type(q) is not int or not 0 <= q < src.K:
                raise ValueError("Invalid median")
            r = 1 / (1 - src.LOW - q * (src.HIGH - src.LOW) / (src.K - 1))
            out[i] = ["gather", commands[i][1], min(3.0, max(1.1, r))]
        result[k] = out
    return result


def median(z):
    if not torch.isfinite(z).all():
        raise ValueError("Invalid distribution")
    return (z.double().softmax(1).cumsum(1) < 0.5).sum(1).clamp_max(src.K - 1).tolist()


def predict(backbone, img, t, cls, reader, nets, item):
    commands = item["decisions"]["original"]
    roles = [v[1] + 1 if v else 0 for v in commands]
    idx = fit.groups(fit.plan(t)[1], roles)
    values = {k: [] for k in ARMS[1:]}

    def corrected(x):
        base, bins = reader(x)
        if len(idx):
            y = torch.tensor(roles)
            j = torch.where(y > 0)[0]
            side = y[j] - 1
            h = reader.layer[:-1](x)[j, side]
            owner = torch.zeros(len(j), dtype=torch.long)
            args = (h, bins[j, side], img.float(), owner)
            z = nets["edge"](*args)
            values["edge"] = median(z)
            values["post"] = median(fit.pool(z, idx))
            values["panel"] = median(nets["panel"](*args, idx))
        return base, bins

    rules, p, m = readouts(backbone, img, t, cls, {"corrected": corrected})["corrected"]
    if rules != commands or m != item["median"] or p != item["p"]:
        raise ValueError("Changed base prediction")
    return {
        "groups": idx.tolist(),
        "bins": values,
        "decisions": decisions(commands, values),
    }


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
        net = fit.Correction()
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
