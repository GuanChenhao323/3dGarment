"""Choose realizable counts from globally compatible assignments at an image-predicted roster."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import cover_sum as kernel
from experiments.structure import repeated_presence as pred

store = pred.store
SPEC = Path("docs/cover-count-marginals.md")
STUDY = "cover_count_marginals"
ARMS = ("cover", "local", "shift")


def candidates(s, build, bank, z, other, raw, v):
    pred.dec.check(s, bank, v, raw, z)
    old = s.offsets[:-1] + np.array(v["picks"])
    try:
        t = build(frozenset(v["slots"]))
    except kernel.Limit as err:
        return {"rejected": str(err), "plans": {k: {"failure": str(err)} for k in ARMS}}
    _, _, best = t.best(z, np.zeros_like(z))
    if abs(best - z[old].sum()) > 1e-5:
        raise ValueError("Original MAP not reproduced")
    logz, prob = t.posterior(z)
    _, shift = t.posterior(other)
    count, _ = t.posterior(np.zeros_like(z))
    local = np.exp(z - np.logaddexp.reduceat(z, s.offsets[:-1])[s.groups])
    if not np.isfinite(logz) or logz < best - 1e-6 or logz > best + count + 1e-6:
        raise ValueError("Invalid partition")
    plans = {}
    ranks = {}
    gains = {}
    fine, broad = s.costs(z)
    for k, p in zip(ARMS, (prob, local, shift), strict=True):
        u = kernel.count_values(s, p)
        ids, value, _ = t.best(z, u)
        if (
            len(ids) != len(old)
            or (s.groups[ids] != np.arange(len(ids))).any()
            or abs(value - u[ids].sum()) > 1e-7
        ):
            raise ValueError("Traceback mismatch")
        delta = value - u[old].sum()
        if delta < -1e-7:
            raise ValueError("Incumbent excluded")
        gains[k] = float(delta)
        if delta <= 1e-10:
            out = v
        else:
            a = s.unpack(ids, fine, broad)
            a["regret"] = a.pop("fine")
            a["mismatch"] = 0
            out = pred.dec.attach(s, a, bank, raw)
            pred.dec.check(s, bank, out, raw, z)
        if out["slots"] != v["slots"]:
            raise ValueError("Roster drift")
        plans[k] = out
        ranks[k] = [float(x) for x in np.bincount(s.codes, weights=p)]
    return {
        "rejected": "",
        "plans": plans,
        "marginals": ranks,
        "gains": gains,
        "joined": t.cost,
        "log_candidates": count,
        "log_partition": logz,
        "mode": best,
    }


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    cfg = read(root / pred.STUDY / "protocol.json")
    m, scores, h = pred.base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.FIT
    )
    if not (
        h == cfg["paired"] == digest(paired / "paired.json")
        and cfg["code"] == digest(Path(pred.__file__))
    ):
        raise ValueError("Changed inputs")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    raw, z = scores["height"]
    z = z.astype(float)

    @lru_cache(maxsize=6)
    def build(roster):
        return kernel.compile_cover(search, roster)

    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "archives": {pred.base.STUDY: pred.CONTROL},
        "fit": pred.FIT,
        "modules": [
            digest(Path(m.__file__)) for m in (kernel, pred, store, pred.dec, pred.base)
        ],
        "helpers": signature(
            (
                "conditional_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "boundary_bundles",
                "anonymous_pattern",
                "plan_typed_links",
            )
        ),
    }

    def process(i, items, sig):
        return candidates(
            search,
            build,
            m["bank"],
            z[i - 1],
            z[i % 500],
            raw[i - 1],
            items[0]["plans"]["height"],
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in pred.base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
