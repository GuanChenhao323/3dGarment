"""Choose among sealed arc candidates using generated projection residuals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_arc_targets import NEW
from ordered_drawings import relative
from paired_program_peers import DEVELOPMENT, archive
from predict_arc_targets import CROSS, FIT, PRED, models, setup
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import structure
from train_arc_targets import descriptors
from visual_gather_votes import FEATURES, features

PLAN = Path("docs/select-arc-targets.md")
NETS = ("interval", "point", "dark", "shift")
MODES = (
    "contour",
    "image",
    *NETS,
    "contact",
    "minimum",
    "total",
    "point_pick",
    "dark_pick",
    "shift_pick",
)


def residual(values, arcs):
    return np.abs(arcs[:, 0, None] / np.asarray(values) - arcs[:, 1, None]).max(0)


def choose(values, arcs, minimum=False):
    err = residual(values, arcs)
    ok = np.flatnonzero(err <= 3)
    return float(values[ok[0] if len(ok) and not minimum else np.argmin(err)])


def select(group, menus, arcs):
    main = menus["interval"]
    picked = {
        "image": group["values"]["image"],
        **{k: v[0] for k, v in menus.items()},
        "contact": choose(main, arcs),
        "minimum": choose(main, arcs, True),
        "total": choose(main, arcs.sum(0, keepdims=True)),
        **{k + "_pick": choose(v, arcs) for k, v in menus.items() if k != "interval"},
    }
    errors = {k: float(residual([v], arcs)[0]) for k, v in picked.items()}
    errors["contour"] = float(
        np.abs(arcs[:, 0] / np.array(group["raw"]) - arcs[:, 1]).max()
    )
    if set(errors) != set(MODES) or not np.isfinite(list(errors.values())).all():
        raise ValueError("Bad residual")
    return {"menus": menus, "values": picked, "errors": errors}


@torch.no_grad()
def readout(text, ops, groups, prior, grid, nets, q, i):
    if not groups:
        return []
    pattern = parse_output(text, "geometry")[0]
    g = json.loads(text)
    seq = [(o[0], o[1], 0) if o else 0 for o in relative(structure(g), ops)]
    feats = descriptors(g, seq)
    z = torch.from_numpy(np.stack(list(feats.values())))
    bykey = {k: {} for k in feats}
    for m in NETS:
        image = q[(i - 1 + 250) % 500] if m == "shift" else q[i - 1]
        if m == "dark":
            image = torch.zeros_like(image)
        net = nets["interval" if m == "shift" else m]
        _, logits = net(z, image.reshape(1, -1).expand(len(z), -1))
        choices = grid[
            logits.argsort(dim=1, descending=True, stable=True)[:, :8]
        ].tolist()
        for k, v in zip(feats, choices, strict=True):
            bykey[k][m] = v
    decisions = []
    for j, row in enumerate(groups):
        menus = bykey[tuple(row["key"])]
        arcs = np.array(
            [
                [pattern.edge(tuple(u)).length() for u in ops[s][1:3]]
                for s in row["slots"]
            ]
        )
        if any(menus[k][0] != prior[k][j][0] for k in NETS) or not np.allclose(
            arcs.sum(0), [row["d"], row["r"]]
        ):
            raise ValueError("Changed first action or arcs")
        decisions.append(select(row, menus, arcs))
    return decisions


def run(feat, val, root, first):
    setup()
    grid, nets = models(root)
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT:
        raise ValueError("Wrong validation")
    paths = [
        ("arc_target_predictions", "predict_arc_targets", NEW),
        ("vector_predictions", "predict_gather_vectors", PRED),
        ("cycle_amounts", "predict_cycle_amounts", CROSS),
    ]
    sources = []
    for folder, script, h in paths:
        path = root / folder
        if digest(path / "all/done.json") != h:
            raise ValueError("Wrong predictions")
        sources.append((path, inputs(path, "all", script)[1]))
    q = torch.from_numpy(features(feat)[1]).float()
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "fit": FIT,
        "sources": [FEATURES, seal, NEW, PRED, CROSS],
        "helpers": signature(
            (
                "predict_arc_targets",
                "train_arc_targets",
                "grade_arc_targets",
                "ordered_drawings",
                "score_stitch_program",
                "project_stitch_addresses",
                "visual_gather_votes",
                "stitch_topology",
                "draw_port_stream",
                "paired_program_peers",
            )
        ),
    }

    def one(i, name):
        p, b, c = [checked(d, f, i) for d, f in sources]
        hashes = [f[name] for _, f in sources]
        if p["input"] != hashes[1:][::-1] or p["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Different inputs")
        rows = (
            None
            if c["geometry"] is None
            else readout(
                texts["geometry"][i - 1],
                c["geometry"]["shape"]["contour"],
                b["plan"]["groups"],
                p["pred"],
                grid,
                nets,
                q,
                i,
            )
        )
        return {"input": hashes, "decisions": rows}

    path = root / "arc_contact"
    rows = archive(path, stamp, first, one)
    print(
        sum(len(r["decisions"] or []) for r in rows),
        digest(path / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "val", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
