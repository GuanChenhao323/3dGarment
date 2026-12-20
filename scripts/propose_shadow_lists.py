"""Decode the shadow planner's unused images, without loading their target plans."""

from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from fit_shadow_planner import inputs, parser, retrieve
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import WIDTH, Search
from resume_option_ratio import save
from seam_fragments import signature


def propose(dec, z):
    base = dec.decode(z)["joint"]
    if "actions" not in base:
        return [], base["failure"]
    cost, broad = dec.costs(z)
    ids = dec.offsets[:-1] + base["picks"]
    first = dec.unpack(ids, cost, broad)
    if (
        first["actions"] != base["actions"]
        or abs(first["fine"] - base["regret"]) > 1e-5
    ):
        raise ValueError("Original mismatch")
    candidates = [first]
    masks = [np.isin(dec.codes, dec.codes[ids])]
    while len(candidates) < WIDTH:
        ids, err = dec.next_plan(cost, masks, candidates[-1]["fine"])
        if err:
            return candidates, err
        candidates.append(dec.unpack(ids, cost, broad))
        masks.append(np.isin(dec.codes, dec.codes[ids]))
    return candidates, "width"


@torch.no_grad()
def run(features, data, serial, plain, root, paired, small, first):
    x, _, folder, m = inputs(features, data, serial, paired, root, small)
    model, keys, vocab = retrieve(x, folder, m)
    dec = Search(keys, vocab)
    z = model.net(x[m["n"] :]).numpy()
    out = folder / "lists"
    out.mkdir(exist_ok=True)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "model": digest(folder / "model/done.json"),
        "helpers": signature(
            (
                "fit_shadow_planner",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "direct_gather_mode",
                "resume_option_ratio",
                "boundary_bundles",
            )
        ),
    }
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    if not (first or small):
        pilot = read(out / "first/done.json")
        if (
            pilot["source"] != h
            or len(pilot["files"]) != 16
            or any(digest(out / k) != v for k, v in pilot["files"].items())
        ):
            raise ValueError("Pilot changed")
    files = {}
    for i in range(16 if first else m["k"]):
        key = f"case_{i + 1:03d}.json"
        path = out / key
        receipt = out / (key + ".sha256")
        if not receipt.exists() or i < 16:
            plans, reason = propose(dec, z[i])
            row = {
                "rank": i + 1,
                "train_rank": i + 1 + m["n"],
                "source": h,
                "candidates": plans,
                "stop": reason,
            }
            save(path, row)
            if not receipt.exists():
                with receipt.open("x") as f:
                    f.write(digest(path))
        row = read(path)
        files[key] = digest(path)
        if (
            files[key] != receipt.read_text()
            or row["rank"] != i + 1
            or row["train_rank"] != m["n"] + i + 1
            or row["source"] != h
        ):
            raise ValueError("Record changed")
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    part = "first" if first else "all"
    finish(out, part, files)
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
