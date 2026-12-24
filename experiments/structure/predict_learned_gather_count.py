"""Apply the three trained gather-count scorers, without target commands."""

import argparse
from pathlib import Path

import torch

from experiments.structure import fit_neural_gather_count as fit

old = fit.old
src = fit.src
model = fit.model
STUDY = "predict_learned_gather_count"
ARCHIVE = "962fbe06bb0b0fceaa183c88626dbb10b5661226486eb6f407918b9cc1d7f25d"


def decisions(item, counts):
    out = {"original": item["decisions"]["original"]}
    for k, n in counts.items():
        if k not in fit.ARMS or not 0 <= n <= len(item["values"]):
            raise ValueError("Bad count")
        out[k] = src.choose(item["values"], set(item["ranking"][:n]))
        if len([v for v in out[k] if v]) != n:
            raise ValueError("Selection mismatch")
    return out


@torch.no_grad()
def run(features, data, serial, plain, root, paired, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = root / fit.STUDY / "full"
    tag = old.read(train / "protocol.json")
    done = old.read(train / "done.json")
    folder = root / src.STUDY
    p = old.read(folder / "protocol.json")
    idx = old.bind(folder, ARCHIVE)
    _, x, cfg = fit.feed.backbone(features, data, serial, plain, "val")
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
    images = {k: fit.features(k, x.double()) for k in fit.ARMS}
    nets = {}
    for k in fit.ARMS:
        f = train / (k + ".pt")
        if old.digest(f) != done["weights"][k]:
            raise ValueError("Changed weights")
        net = fit.Count().double()
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets[k] = net.eval()
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": tag["spec"],
        "archive": ARCHIVE,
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
            v, base = fit.grid(item["p"])
            if base.argmax().item() != sum(
                bool(u) for u in item["decisions"]["original"]
            ):
                raise ValueError("Original changed")
            scores = {
                k: net(v[None], base[None], images[k][i - 1 : i])[0]
                for k, net in nets.items()
            }
            if not all(torch.isfinite(t).all() for t in scores.values()):
                raise ValueError("Nonfinite count score")
            counts = {k: int(t.argmax()) for k, t in scores.items()}
            rows.append(
                {
                    "rank": i,
                    "input": idx[f"case_{i:03d}.json"],
                    "scores": {k: t.tolist() for k, t in scores.items()},
                    "decisions": decisions(item, counts),
                }
            )
        model.save(out, part, rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
