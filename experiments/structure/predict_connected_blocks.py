"""Generate panel-block replacements from image neighbors before reference access."""

import argparse
import json
from pathlib import Path

import seam_fragments as sf
import torch
from torch.nn.functional import normalize

from experiments.structure import connected_blocks as blocks
from experiments.structure import fit_contact_counts as inputs

old = inputs.old
model = inputs.model
STUDY = "predict_connected_blocks"
SPEC = Path("docs/connected-replacement.md")
MODES = ("serial", "one", "two")
ARCHIVE = inputs.vote.SOURCES["plans"]


def neighbors(train, val):
    sim = normalize(val, dim=1) @ normalize(train, dim=1).T
    if not torch.isfinite(sim).all():
        raise ValueError("Invalid image scores")
    return torch.argsort(sim, dim=1, descending=True, stable=True)[:, :32].tolist()


def generate(host, bank, ids, rotated):
    result = {}
    for ranks, prefix in ((ids, ""), (rotated, "shift_")):
        donors = [(i + 1, bank[i]) for i in ranks]
        for k in MODES:
            result[prefix + k] = blocks.proposals(host, donors, k)
    return result


@torch.no_grad()
def run(features, data, serial, plain, paired, root, full, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = inputs.backbone(features, data, serial, plain, "train")
    _, v, p = inputs.backbone(features, data, serial, plain, "val")
    if (
        cfg != p
        or cfg["paired"] != old.digest(paired / "paired.json")
        or (len(x), len(v)) != (10000, 500)
    ):
        raise ValueError("Cohort drift")
    bank = sf.corpus(data)
    if len(bank) != len(x):
        raise ValueError("Bank drift")
    index = neighbors(net.image(x), net.image(v))
    inp = root / "plans"
    plans = old.bind(inp, ARCHIVE)
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archive": ARCHIVE,
        "modules": [
            old.digest(Path(m.__file__)) for m in (blocks, sf, inputs, old, model)
        ],
        "helpers": model.signature(
            (
                "layout_control",
                "stitch_topology",
                "train_pair_readout",
                "train_serial_plain",
                "anonymous_pattern",
                "anonymous_model",
                "mate_image_features",
            )
        ),
        "train": inputs.digest(x),
        "val": inputs.digest(v),
        "paired": cfg["paired"],
        "data": old.digest(data / "protocol.json"),
        "plain": old.digest(plain / "done.json"),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    source = old.digest(out / "protocol.json")
    if full and not published:
        old.base.check(out, "first")
    rows = []
    for i in range(1, 501 if full else 9):
        name = f"case_{i:03d}.json"
        item = old.checked(inp, plans, i)
        host = sf.split(item["plans"]["joint"]["actions"])
        ids, rotate = index[i - 1], index[i % 500]
        meta = {
            "rank": i,
            "input": plans[name],
            "neighbors": [[j + 1 for j in z] for z in (ids, rotate)],
        }
        path = out / name
        if i > 8 and not published and path.exists():
            record = old.read(path)
            if record.pop("source") != source or any(
                record[k] != v for k, v in meta.items()
            ):
                raise ValueError("Bad restart")
        else:
            record = {**meta, "outputs": generate(host, bank, ids, rotate)}
            if not published and not path.exists():
                tmp = path.with_suffix(".pending")
                try:
                    old.record_json(
                        tmp, json.loads(json.dumps({"source": source, **record}))
                    )
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        rows.append(record)
        if i <= 8 or i % 25 == 0:
            print(
                i,
                {k: len(v["items"]) for k, v in record["outputs"].items()},
                flush=True,
            )
        if i == 8:
            model.save(out, "first", rows, published)
    if full:
        model.save(out, "all", rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
