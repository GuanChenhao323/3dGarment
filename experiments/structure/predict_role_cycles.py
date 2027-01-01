"""Generate paired layouts from a training vocabulary of panel-local sequences."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from experiments.structure import panel_role_cycles as core
from experiments.structure import predict_height_routing as height

STUDY = "draw_role_cycles"
SPEC = Path("docs/panel-role-cycles.md")
FIT = "5604f9cbde30b0f753a97a2a50ed18768871e71b2d7734ab20cb7b2053849872"
OLD = "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab"
ARMS = ("height", "shape", "joint", "counts", "late")
dec = height.dec
reg = height.fit.reg


def vocabulary(features, data, serial, plain, paired, m):
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, 10000)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Labels drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as shap:
        bank, width, parent, t, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            shap["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if reg.compact([keys, vocab, bank, width, parent.tolist(), stats]) != reg.compact(
        [m[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")]
    ):
        raise ValueError("Vocabulary drift")
    search = dec.Search(keys, vocab)
    result = [core.Domain(search, bank, t["typed"].numpy(), b) for b in (False, True)]
    if any(not np.array_equal(v.parent, parent.numpy()) for v in result):
        raise ValueError("Invalid incidence")
    print("sequences", *[len(v.support) for v in result], flush=True)
    return result


def generate(domains, bank, raw, merged, base):
    shape, typed = domains
    search = typed.search
    dec.check(search, bank, base, raw, merged)
    initial = search.offsets[:-1] + base["picks"]
    solutions, cost = core.select(domains, raw, merged, initial)
    fine, broad = search.costs(merged)
    plans = {}
    for k in ARMS:
        ids, status, calls = solutions[k]
        if ids is None:
            plans[k] = {"failure": status, "calls": calls}
            continue
        p = typed.parent[ids]
        chosen = search.unpack(p, fine, broad)
        biased = raw.copy()
        biased[ids] = raw.max() + 1
        v = dec.attach(search, chosen, bank, biased)
        v.update(
            status=status,
            calls=calls,
            cost=float(cost[ids].sum()),
            refined=ids.tolist(),
            unsigned_bad=shape.violations(ids),
            typed_bad=typed.violations(ids),
        )
        if (k != "height" and v["unsigned_bad"]) or (
            k not in ("height", "shape") and v["typed_bad"]
        ):
            raise ValueError("Unwitnessed cycle")
        if k in ("height", "shape"):
            normal = dec.attach(search, chosen, bank, raw)
            if v["operations"] != normal["operations"]:
                raise ValueError("Changed unconstrained operation")
        if k == "height" and any(
            v[m] != base[m]
            for m in ("actions", "slots", "operations", "picks", "mode", "stitches")
        ):
            raise ValueError("Different Height output")
        plans[k] = v
    return {"plans": plans}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, pair = height.load_bank(
        root, features, data, serial, plain, tower, cells, FIT
    )
    if pair != digest(paired / "paired.json"):
        raise ValueError("Wrong pairing")
    domains = vocabulary(features, data, serial, plain, paired, m)
    raw, merged = scores["height"]
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "core": digest(Path(core.__file__)),
        "height": digest(Path(height.__file__)),
        "archives": {"height_draw": OLD},
        "fit": FIT,
        "paired": pair,
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "decode_regional_programs",
                "train_typed_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "read_bundle_roles",
            )
        ),
    }

    def process(i, items, sig):
        return generate(
            domains, m["bank"], raw[i - 1], merged[i - 1], items[0]["plans"]["height"]
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in height.fit.ARGS:
        p.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
