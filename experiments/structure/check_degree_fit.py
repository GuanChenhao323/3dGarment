"""Compare evaluation-mode probabilities to fitted constant tables on training only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from predict_stitch_program import digest, read, record_json

from experiments.structure import train_degree_forest as fit

check = fit.check
SPEC = Path("docs/degree-forest-fit.md")
STUDY = "degree_forest_calibration"


def assess(target, pred, widths):
    n, m = target.shape
    check(m == len(widths) and pred.shape == (n, sum(widths)))
    hits = [0, 0]
    costs = []
    for j, q in enumerate(np.split(pred, np.cumsum(widths)[:-1], axis=1)):
        y = target[:, j]
        p = np.bincount(y, minlength=widths[j]) / n
        check(np.max(abs(q.sum(1) - 1)) < 1e-9 and q.min() > 0)
        hits[0] += int((p.argmax() == y).sum())
        hits[1] += int((q.argmax(1) == y).sum())
        costs.append([-np.log(p[y]).mean(), -np.log(q[np.arange(n), y]).mean()])
    loss = np.array(costs)
    return [
        {
            "arm": k,
            "n": n,
            "pairs": m,
            "top": hits[j],
            "loss_micro": round(float(loss[:, j].sum()) * 1e6),
            "lower": int((loss[:, j] < loss[:, 1 - j]).sum()),
        }
        for j, k in enumerate(("constant", "image"))
    ]


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, trained, published):
    fit.reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = root / fit.STUDY
    _, _, cfg = fit.reg.backbone(features, data, serial, plain, "train")
    h = read(src / "all/done.json")
    check(
        read(src / "protocol.json") == fit.stamp(root, features, tower, cells, cfg)
        and trained == digest(src / "all/done.json")
        and digest(src / "all/head.pt") == h["hash"]
        and h["source"] == digest(src / "protocol.json")
        and h["n"] == 10000
    )
    keys, vocab, y, _ = fit.reg.train_rows(data, paired, cfg, 10000)
    graph, target = fit.tree(keys, vocab, y.numpy())
    check(graph == h["graph"])
    x, state = fit.reg.visual(features, tower, cells, "train", 10000)
    for k, v in state.items():
        check(
            np.array_equal(
                v, np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False)
            )
        )
    widths = [a * b for a, b in fit.sizes(graph)]
    net = fit.network(h["dim"], widths)
    net.load_state_dict(
        torch.load(src / "all/head.pt", map_location="cpu", weights_only=True)
    )
    check(fit.reg.parameters(net) == h["weights"])
    prob = np.concatenate(list(fit.kernels(net, x, widths)))
    check(np.allclose(prob.mean(0), h["mean"], rtol=1e-12, atol=1e-14))
    rows = assess(target.numpy(), prob, widths)
    name = "degree_forest_fit.csv"
    f = root / STUDY / "all"
    meta = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": trained,
        "rows": rows,
    }
    if not published:
        f.mkdir(parents=True, exist_ok=True)
        if not (f / name).exists():
            with (f / name).open("xb") as w:
                w.write(render(rows))
        record_json(f / "done.json", meta)
    check(meta == read(f / "done.json") and render(rows) == (f / name).read_bytes())
    if published:
        check(render(rows) == Path("reports", name).read_bytes())
    print(rows, digest(f / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.original.height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("trained")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
