"""Issue anonymous and image-fused commands on autonomous sewing graphs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_realized_graphs import named
from predict_stitch_program import digest, read

from experiments.structure import fit_incident_reader as training
from experiments.structure import layout_reader as layout

SPEC = Path("docs/incident-transfer.md")
STUDY = "incident_transfer"
SPLIT = "b9a399ec131681e0234b3252f3fea790bb42cd6d4b5a2fb4f62dc031eea69c62"
model = training.model
store = layout.store
base = layout.prev
ARMS = tuple(a + suffix for a in model.ARMS for suffix in ("", "_mix", "_grid"))


def restore(root, receipt):
    path = root / training.STUDY
    record = read(path / "protocol.json")
    meta = read(path / "refit/done.json")
    original = read(path / "all/done.json")
    if not (
        record["code"] == digest(Path(training.__file__))
        and record["features"] == digest(Path(model.__file__))
        and digest(path / "all/done.json") == SPLIT
        and digest(path / "refit/done.json") == receipt
        and meta["source"] == original["source"] == digest(path / "protocol.json")
        and original["chosen"] == "pair"
        and meta["train_seams"] == 301662
        and meta["validation"] == 0
    ):
        raise ValueError("Reader source drift")
    result = {}
    for arm in model.ARMS:
        w = path / "refit" / (arm + ".pt")
        if digest(w) != meta[arm]["weights"]:
            raise ValueError("Different weights")
        state = torch.load(w, map_location="cpu", weights_only=True)
        net = model.Reader()
        net.load_state_dict(state["weights"])
        result[arm] = (net.eval(), state["mean"], state["std"])
    return result


@torch.no_grad()
def evidence(x, arm, reader):
    net, mu, sd = reader
    z = model.normalize(x, mu, sd, arm)
    logits, h = net(z)
    logp = logits.double().log_softmax(1).numpy()
    values = np.zeros((len(z), 5))
    for j, grid in enumerate(model.GRIDS):
        q = net.amount[j](h).argmax(-1).numpy()
        values[:, 1 + 2 * j : 3 + 2 * j] = np.array(grid)[q]
    direct = model.emit(net.predict(z))
    return direct, logp, values


def role(op):
    return 0 if not op else (1 if op[0] == "ease" else 3) + op[1]


def fuse(rows, bank, logp, values):
    median = [None] * len(logp)
    grid = median.copy()
    trace = []
    for r in rows:
        pos = r["slots"]
        options = [base.old.commands(c, v) for c, v, _ in bank[r["idx"]]]
        score = []
        for prob, ops in zip(r["probs"], options, strict=True):
            evidence = sum(
                logp[i, role(x)] for i, x in zip(pos, ops, strict=True)
            ) / len(pos)
            score.append(np.log(prob) + evidence if prob > 0 else -np.inf)
        j = int(np.argmax(score))
        trace.append(j)
        for i, x in zip(pos, options[j], strict=True):
            if median[i] is not None:
                raise ValueError("Repeated position")
            median[i] = x
            grid[i] = [*x[:2], float(values[i, role(x)])] if x else 0
    if None in median:
        raise ValueError("Missing decision")
    return median, grid, trace


def propose(items, sig, bank, search, readers):
    q, h = items
    if q["input"][layout.HEIGHT] != sig[layout.HEIGHT] or q["rank"] != h["rank"]:
        raise ValueError("Different inputs")
    p = h["plans"]["height"]
    base.reconstruct(search, bank, p, q["rows"])
    x = torch.from_numpy(model.features(*named(p)))
    commands = {}
    choices = {}
    for arm in model.ARMS:
        direct, logp, values = evidence(x, arm, readers[arm])
        med, grid, ids = fuse(q["rows"], bank, logp, values)
        commands[arm] = direct
        commands[arm + "_mix"] = med
        commands[arm + "_grid"] = grid
        choices[arm] = ids
    return {"commands": commands, "choices": choices}


def run(root, receipt, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    readers = restore(root, receipt)
    cfg = read(root / layout.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if digest(path) != base.old.BANK or cfg["archives"][base.STUDY] != layout.PARENT:
        raise ValueError("Layout inputs changed")
    m = read(path)
    search = base.old.pred.decoder(m)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "split": SPLIT,
        "refit": receipt,
        "archives": cfg["archives"],
        "bank": digest(path),
        "parent": digest(Path(base.__file__)),
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: propose(items, sig, m["bank"], search, readers),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
