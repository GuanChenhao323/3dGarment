"""Change only the construction residual scale on autonomous plans."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from contour_covariance import FILES, draw, prior, restore, stats, system
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from replay_covariance_losses import optimize
from scipy.linalg import block_diag
from seam_fragments import signature

SOURCE = "4e12a133ede3b92853dc57afa48156dd90a203a68e8a60f663f48fb923acbdda"
PLAN = Path("docs/stronger-construction.md")


def construct(fit, bank, plan, free, c):
    slots, _ = restore(fit, plan, False)
    keys = [(a[0], t) for a, t in sorted(slots.items())]
    arrays = [
        prior(np.asarray(p["verts"], float), bank[k], "full")
        for p, k in zip(free["panels"], keys, strict=True)
    ]
    aa, hh, pp = zip(*arrays, strict=True)
    a = np.concatenate(aa)
    if draw(free, a) != c["drawings"]["prior"]:
        raise ValueError("Different anchor")
    try:
        steps, x, costs = next(
            optimize(a, block_diag(*hh), block_diag(*pp), system(free, c["rules"]), 16)
        )
        if steps != 4:
            raise ValueError("Wrong iteration cap")
        return {"drawing": draw(free, x), "costs": costs}
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {
            "drawing": {"status": "generation_rejected", "reason": str(exc)},
            "costs": [],
        }


def run(root, paired, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parents = {
        "contour_covariance": "contour_covariance",
        "plans": FILES["plans"],
        "draw": FILES["draw"],
    }
    src = {k: inputs(root / k, "all", v) for k, v in parents.items()}
    m = src["contour_covariance"][0]
    h = {k: digest(root / k / "all/done.json") for k in src}
    fitfile = root.parent / "fit/all/done.json"
    file = paired / "geometry.train.jsonl"
    if not (
        h["contour_covariance"] == SOURCE
        and all(h[k] == m["sources"][k] for k in ("plans", "draw"))
        and digest(fitfile) == m["fit"]
        and digest(paired / "paired.json") == m["paired"]
        and digest(file) == read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Changed training source")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(PLAN),
        "helpers": {
            **m["helpers"],
            **signature((*parents.values(), "replay_covariance_losses")),
        },
    }
    fit = read(fitfile)
    bank = stats(file)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: v[1][name] for k, v in src.items()}
        c, p, b = [checked(root / k, v[1], i) for k, v in src.items()]
        if not all(sig[k] == c["input"][k] for k in ("plans", "draw")):
            raise ValueError("Mispaired proposal")
        free = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]["geometry"]
        rows.append(
            {
                "rank": i,
                "input": sig,
                **construct(fit, bank, p["plans"]["joint"], free, c),
            }
        )
    seal(root / "stronger", meta, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
