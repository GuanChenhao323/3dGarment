"""Adjust structural scores before exact cover on the six frozen native fits."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_port_stream import checked
from local_choices import FROZEN
from plan_conditional_links import private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from repeat_typed_draw import restore
from repeat_typed_fit import SEED
from repeat_typed_grade import ALL
from seam_fragments import signature
from train_typed_links import Slots, backbone, pool

from sewable.gen.stitch_program import compact

ARMS = ("typed", "marginal")
POLICIES = ("base", "count", "detail", "fine")
SPEC = Path("docs/structural-frequency.md")


def corrections(keys, vocab, counts):
    pooled = []
    for k, options, c in zip(keys, vocab, counts, strict=True):
        buckets = [
            (sum(item) if item else -1) if len(k) == 1 else len(item)
            for item in options
        ]
        total = Counter()
        for b, n in zip(buckets, c, strict=True):
            total[b] += n + 0.5
        pooled.extend(total[b] for b in buckets)
    raw = np.concatenate(counts) + 0.5
    coarse = np.array(pooled)
    if (raw > coarse).any() or np.any(raw <= 0):
        raise ValueError("Invalid frequencies")
    adjustments = {
        "count": -0.5 * np.log(coarse),
        "detail": -0.5 * np.log(raw / coarse),
        "fine": -0.5 * np.log(raw),
    }
    if not np.allclose(
        adjustments["count"] + adjustments["detail"],
        adjustments["fine"],
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("Invalid prior decomposition")
    return adjustments


def count_options(data, paired, cfg, m):
    keys, vocab, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([keys, vocab]) != compact([m["keys"], m["vocab"]]):
        raise ValueError("Changed dictionary")
    counts = np.bincount(y.numpy().ravel(), minlength=len(m["bank"]))
    for i, c in enumerate(m["bank"]):
        if c and sum(x[2] for x in c) != counts[i]:
            raise ValueError("Mismatched training program")
    groups = np.split(counts, np.cumsum(list(map(len, vocab)))[:-1])
    if any(v.sum() != 10000 for v in groups):
        raise ValueError("Bad group sizes")
    return [x.tolist() for x in groups]


def plans(i, dec, search, bank, old, raw, z, bias):
    ix = dec.offsets[:-1] + np.asarray(old["picks"])
    w = search.unpack(ix, *search.costs(z))
    replay = attach(dec, w, bank, raw)
    if abs(w["fine"] - old["regret"]) > 1e-5 or any(
        replay[k] != old[k]
        for k in ("slots", "operations", "mode", "stitches", "actions")
    ):
        raise ValueError(f"Different model at {i}")
    out = {"base": old}
    for k, delta in bias.items():
        choice = dec.decode(z + delta)["joint"]
        v = attach(dec, choice, bank, raw)
        if "actions" in v:
            picked = dec.offsets[:-1] + np.asarray(v["picks"])
            gap = (z.astype(float) + delta)[picked].sum() - (z.astype(float) + delta)[
                ix
            ].sum()
            if gap < -1e-5 or v["mismatch"]:
                raise ValueError("Invalid cover")
        out[k] = v
    return out


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = [root / "typed_draw", root / "typed_repeat_draw"]
    a, ai = inputs(src[0], "all", "plan_typed_links")
    b, bi = inputs(src[1], "all", "repeat_typed_draw")
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if not (
        tuple(digest(p / "all/done.json") for p in src) == FROZEN
        and a["paired"] == b["paired"] == cfg["paired"]
        and len(x) == 500
        and b["baseline"] == FROZEN[0]
        and a["fit"] == digest(fit / "done.json")
        and b["fit"] == digest(root / "typed_repeats/all/done.json")
    ):
        raise ValueError("Unpaired inputs")
    dec, bank, scores, _ = restore(root, data, plain, cfg, x)
    search = Search(dec.keys, dec.vocab)
    for k in ARMS:
        net = Slots(x.size(1), [range(j) for j in m["width"]])
        file = fit / (k + ".pt")
        if digest(file) != m["fits"][k]["hash"]:
            raise ValueError("Old weights")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        scores[SEED, k] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(bank)).numpy(),
        )

    out = root / "frequency_draw"
    out.mkdir(exist_ok=True)
    count_path = out / "frequencies.json"
    if first or replay:
        counts = count_options(data, paired, cfg, m)
        record_json(count_path, counts)
    bias = corrections(dec.keys, dec.vocab, read(count_path))
    if digest(paired / "paired.json") != cfg["paired"]:
        raise ValueError("Different training inputs")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "draw_forest_programs",
                "local_choices",
                "repeat_typed_draw",
                "plan_typed_links",
                "train_typed_links",
                "decode_boundary_bundles",
                "propose_bundle_graphs",
                "train_pair_readout",
                "boundary_bundles",
            )
        ),
        "plan": digest(SPEC),
        "paired": cfg["paired"],
        "sources": list(FROZEN),
        "counts": digest(count_path),
        "fit": a["fit"],
        "extra": b["fit"],
    }

    def one(i):
        name = f"case_{i:03d}.json"
        old = checked(src[0], ai, i)
        rep = checked(src[1], bi, i)
        if rep["input"] != ai[name]:
            raise ValueError("Changed inputs")
        runs = {}
        for s in ALL:
            base = old["plans"] if s == ALL[0] else rep["plans"][s]
            runs[s] = {}
            for k in ARMS:
                raw, pooled = scores[int(s), k]
                runs[s][k] = plans(
                    i, dec, search, bank, base[k], raw[i - 1], pooled[i - 1], bias
                )
        return {"input": [ai[name], bi[name]], "runs": runs}

    batch(out, meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
