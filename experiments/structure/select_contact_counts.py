"""Score one proposal per image without access to prior votes or evaluation labels."""

import argparse
from pathlib import Path

import torch

from experiments.structure import fit_contact_counts as fit

old = fit.old
model = fit.model
vote = fit.vote
STUDY = "select_contact_counts"
TRAIN = "fd8214d6ff74b5325aeb4b0f30bdcb7b6d6813a0ca5846613bce581b7e1a0ab4"
ARCHIVES = {k: vote.SOURCES[k] for k in (vote.src.STUDY, "degree_coverage/predict")}
POLICIES = ("direct", "auxiliary", "parts", "sum", "prior", "rotated")


def measures(tce, direct, joint, rotated, prior):
    t, c, e = tce
    if t != c + e or c < 1 or e < 0 or t >= fit.K:
        raise ValueError("Invalid decomposition")

    def score(z):
        return (z[1, c] + z[2, e]).item()

    return {
        "direct": direct[0, t].item(),
        "auxiliary": joint[0, t].item(),
        "parts": score(joint),
        "sum": torch.logsumexp(joint[1, : t + 1] + joint[2, : t + 1].flip(0), 0).item(),
        "prior": score(prior),
        "rotated": score(rotated),
    }


def choose(items, *heads):
    counts = [list(fit.amounts(fit.plan(z["candidate"]["actions"])[1])) for z in items]
    if not 1 <= len(counts) <= 4:
        raise ValueError("Wrong list length")
    scores = [measures(row, *heads) for row in counts]
    pick = {k: max(range(len(items)), key=lambda j: scores[j][k]) for k in POLICIES}
    return {"counts": counts, "scores": scores, "pick": pick}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, published):
    old.private(root)
    x, cfg = fit.prepare(features, data, serial, plain, paired, "val")
    folder = root / fit.FIT / "full"
    info = old.read(folder / "protocol.json")
    done = old.read(folder / "done.json")
    if (
        old.digest(folder / "done.json") != TRAIN
        or old.digest(folder / "protocol.json") != done["source"]
        or info
        != {
            **cfg,
            "small": False,
            "pilot": old.digest(folder.parent / "small/done.json"),
        }
    ):
        raise ValueError("Training drift")
    if (
        old.read(root / vote.src.STUDY / "protocol.json")["paired"]
        != cfg["cfg"]["paired"]
    ):
        raise ValueError("Different paired manifest")
    heads = {}
    for k in fit.ARMS:
        file = folder / (k + ".pt")
        if old.digest(file) != done["weights"][k]:
            raise ValueError("Weights changed")
        net = fit.network()
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        heads[k] = net.eval()(x).double()
        if not torch.isfinite(heads[k]).all():
            raise ValueError("Invalid logits")
    prior = (torch.tensor(done["freq"], dtype=torch.double) + 1).log()
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": cfg["spec"],
        "train": TRAIN,
        "images": fit.digest(x),
        "modules": [old.digest(Path(m.__file__)) for m in (fit, vote, old, model)],
        "archives": ARCHIVES,
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(n):
            sig = [idx[f"case_{i + 1:03d}.json"] for _, idx in arc]
            fresh, control = [old.checked(p, idx, i + 1) for p, idx in arc]
            if fresh["input"] != [control["plan"], sig[1]]:
                raise ValueError("Unpaired lists")
            banks = {k: control["outputs"][k]["items"] for k in vote.BANKS[:-1]}
            banks["distinct"] = fresh["items"]
            if any(v[0] != fresh["items"][0] for v in banks.values()):
                raise ValueError("Different first proposals")
            outputs = {
                k: choose(
                    v,
                    heads["direct"][i],
                    heads["joint"][i],
                    heads["joint"][(i + 250) % 500],
                    prior,
                )
                for k, v in banks.items()
            }
            rows.append({"rank": i + 1, "input": sig, "outputs": outputs})
        model.save(out, part, rows, published)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "paired", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
