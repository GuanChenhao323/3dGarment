"""Commit to a single directed operation vector per bundle during exact cover."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from decode_structural_frequency import plans
from draw_forest_programs import batch
from draw_port_stream import checked
from local_choices import FROZEN
from plan_conditional_links import private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from repeat_typed_draw import restore
from repeat_typed_fit import SEED
from repeat_typed_grade import ALL
from seam_fragments import signature
from train_typed_links import ARMS, Slots, backbone, pool

SPEC = Path("docs/joint-command-choice.md")


def adjustments(raw, pooled, parent):
    """Apply max-r minus log-sum-exp-r at the structural option. Preserve singleton scores."""
    z = np.asarray(raw, dtype=float)
    group = np.asarray(parent)
    m = np.asarray(pooled, dtype=float)
    if (
        z.ndim != 2
        or m.ndim != 2
        or z.shape[0] != m.shape[0]
        or group.shape != (z.shape[1],)
    ):
        raise ValueError("Bad score shape")
    if not np.array_equal(np.unique(group), np.arange(m.shape[1])) or np.any(
        np.diff(group) < 0
    ):
        raise ValueError("Non-contiguous parent groups")
    start = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    mx = np.maximum.reduceat(z, start, axis=1)
    mass = np.add.reduceat(np.exp(z - mx[:, group]), start, axis=1)
    if not np.isfinite(z).all() or not np.allclose(
        m, mx + np.log(mass), rtol=2e-7, atol=1e-6
    ):
        raise ValueError("Pooled scores disagree")
    return mx - m


def penalties(d, i, typed):
    if len(d) != 500 or i not in range(1, 501):
        raise ValueError("Unpaired image")
    result = {"joint": d[i - 1]}
    if typed:
        result["shift"] = d[(i - 1 + 250) % 500]
    return result


def trade(dec, base, proposal, z, delta):
    if "actions" not in proposal:
        return None
    a = dec.offsets[:-1] + np.asarray(base["picks"])
    b = dec.offsets[:-1] + np.asarray(proposal["picks"])
    loss = float(np.asarray(z, float)[a].sum() - np.asarray(z, float)[b].sum())
    gain = float(delta[b].sum() - delta[a].sum())
    if loss < -1e-5 or gain + 1e-5 < loss:
        raise ValueError("Dominated objective")
    return [round(loss, 8), round(gain, 8)]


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

    out = root / "command_choice"
    diffs = {k: adjustments(*v, m["parent"]) for k, v in scores.items()}
    if digest(paired / "paired.json") != cfg["paired"]:
        raise ValueError("Different training inputs")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "draw_forest_programs",
                "decode_structural_frequency",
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
                bias = penalties(diffs[int(s), k], i, k == "typed")
                runs[s][k] = plans(
                    i, dec, search, bank, base[k], raw[i - 1], pooled[i - 1], bias
                )
                for key, delta in bias.items():
                    proposal = runs[s][k][key]
                    proposal["trade"] = trade(
                        dec, base[k], proposal, pooled[i - 1], delta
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
