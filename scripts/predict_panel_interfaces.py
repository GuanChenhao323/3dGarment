"""Generate anonymous panel substitutions without reading reference actions or rules."""

import argparse
import math
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from panel_interfaces import CAP, proposals
from predict_completed_pairs import restore
from predict_panel_paths import sources
from predict_panel_splices import logscore
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone


def predict(decoder, img, base):
    paths = [a for _, a in base]
    variants = proposals(paths)
    unique = {
        bytes(a["actions"]): a["actions"] for rows in variants.values() for a in rows
    }
    seqs = list(unique.values())
    scores = []
    for lo in range(0, len(seqs), 64):
        scores.extend(logscore(decoder, img, seqs[lo : lo + 64]))
    lookup = dict(zip(unique, scores, strict=True))
    picks = {}
    for m, rows in variants.items():
        for r in rows:
            r["native"] = lookup[bytes(r["actions"])]
        scores = [base[0][0], *[r["native"] for r in rows]]
        if not all(map(math.isfinite, scores)):
            raise ValueError("Invalid score")
        picks[m] = max(range(len(scores)), key=scores.__getitem__) - 1
    return {"paths": variants, "picks": picks}


@torch.no_grad()
def run(features, data, serial, plain, prior, trained, guide, votes, draw, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, _ = restore(trained, prior, cfg, x, False)
    decoder = nets["detached"][0]
    roots = [guide, votes, draw]
    names = ("guide_openings", "predict_fragment_votes", "draw_fragment_votes")
    meta, h = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["train"] != cfg["images"]
        or meta[1]["paired"] != cfg["paired"]
        or meta[2]["pred"] != digest(votes / "all/done.json")
        or meta[2]["guide"] != digest(guide / "all/done.json")
        or meta[2]["weights"][0] != digest(trained / "done.json")
    ):
        raise ValueError("Different archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "panel_interfaces",
                    "predict_panel_paths",
                    "predict_panel_splices",
                    "predict_completed_pairs",
                    "probe_opening_bits",
                    "anonymous_pattern",
                    "train_pair_readout",
                )
            ),
            "paired": cfg["paired"],
            "weights": meta[2]["weights"][0],
            "cap": CAP,
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        g, v, d = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        hashes = [hh[f] for hh in h]
        if v["guide"] != hashes[0] or d["input"][:2] != hashes[1::-1]:
            raise ValueError("Mixed cases")
        z = predict(decoder, x[i - 1 : i], sources(g, v, d))
        record_json(out / f, {"rank": i, "source": stamp, "input": hashes, **z})
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "prior",
        "trained",
        "guide",
        "votes",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
