"""Change only the candidate filter. Reuse sealed scores and drawings for retained intact graphs."""

import argparse
from pathlib import Path

import torch
from fragment_pool import library
from grade_fragments import checked
from predict_anonymous import models_and_data
from predict_fragments import choose, render, scores
from predict_slots import models
from predict_stitch_program import digest, read, record_json
from screen_fragments import screen
from seam_fragments import seal


@torch.no_grad()
def evidence(net, x):
    z = net.encoder(x)
    n = torch.arange(1, 41)
    lp = net.count(z)[0].log_softmax(-1)
    _, logits = net.panels(z.expand(40, -1), n, 40)
    return lp.numpy(), logits.log_softmax(-1).numpy()


def rerank(i, serial, x, old, whole, mixed, audit):
    paths = [t for t, info in whole]
    src = [list(info) for t, info in whole]
    if (
        old["rank"] != i
        or [bytes(old["paths"][j]) for j in old["whole"]["ids"]] != paths
        or old["whole"]["ids"] != list(range(len(paths)))
        or old["sources"][: len(src)] != src
    ):
        raise ValueError("Changed retrieval")
    lp = old["sums"][: len(paths)]
    extra = [(t, info) for t, info in mixed if len(info) > 1]
    if extra:
        new = [t for t, _ in extra]
        lp.extend(scores(serial["program"], x, new))
        paths.extend(new)
        src.extend(list(info) for _, info in extra)
    lookup = {t: j for j, t in enumerate(paths)}
    ix = [lookup[t] for t, _ in mixed]
    select = choose(lp, paths, ix, True)
    total = choose(lp, paths, ix, False)
    redraw = render(serial, x, paths[select], i)
    return {
        "rank": i,
        "paths": [list(t) for t in paths],
        "sources": src,
        "sums": lp,
        "whole": old["whole"],
        "mixed": dict(ids=ix, mean=select, sum=total, **redraw),
        "audit": audit,
    }


def run(features, data, fit, plan, serial, baseline, pred, out):
    checked(baseline, pred)
    order, _ = seal(
        out,
        features,
        data,
        fit,
        plan,
        Path(__file__),
        (
            "screen_fragments",
            "fragment_pool",
            "predict_fragments",
            "predict_anonymous",
            "anonymous_model",
            "slot_net",
            "grade_fragments",
            "score_stitch_program",
        ),
    )
    prev = read(pred / "protocol.json")
    cur = read(out / "protocol.json")
    if any(prev[k] != cur[k] for k in ("ranking", "similarity", "fit", "data", "plan")):
        raise ValueError("Different image retrieval")
    nets, v, proofs = models(features, data, fit)
    drawing, x, weights = models_and_data(features, data, serial)
    if weights != read(pred / "prediction.json")["models"] or not torch.equal(v, x):
        raise ValueError("Changed redraw")
    record_json(
        out / "prediction.json",
        {
            "source": digest(out / "protocol.json"),
            "original": digest(pred / "done.json"),
            "models": weights,
            "filter": proofs,
        },
    )
    rows, known = library(data)
    files = {}
    for i, ids in enumerate(order, 1):
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            whole, mixed, audit = screen(
                rows, known, ids, *evidence(nets["program"], v[i - 1 : i])
            )
            obj = rerank(
                i, drawing, x[i - 1 : i], read(pred / path.name), whole, mixed, audit
            )
            record_json(path, obj)
        if read(path)["rank"] != i:
            raise ValueError("Broken rank")
        files[path.name] = digest(path)
        if i == 8 or i % 25 == 0:
            print(i, flush=True)
    record_json(
        out / "done.json", {"source": digest(out / "prediction.json"), "files": files}
    )
    print("sealed", len(x), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "plan", "serial", "baseline", "pred", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
