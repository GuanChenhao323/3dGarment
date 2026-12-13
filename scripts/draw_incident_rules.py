"""Solve blind incident predictions on frozen image-only drawings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_design_pool import pick, prior_entry
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_anonymous import trajectory
from predict_inverse_gather import prior
from predict_part_aux import helpers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_incident_rules import ARMS, decode, endpoints, graphs, load
from train_incident_rules import helpers as training
from train_pair_readout import backbone, encode
from train_stitch_vertex import links


def proposals(net, image, seq, models, status):
    if status != "ok":
        return {m: [] for m in ARMS}
    h, _, v = encode(net, image, trajectory(seq)[None], torch.tensor([len(seq)]))
    idx, nxt, *_ = links(seq)
    a = idx[:, :2].flatten()
    edges = torch.stack([a, nxt[a]], 1)
    feat = endpoints(torch.cat([h[0], v[0, :, :2]], 1), edges)
    graph = graphs(edges)
    return {m: decode(models[m](feat, graph[:, j])) for j, m in enumerate(ARMS)}


def project(task):
    path, meta, d, plans = task
    if not path.exists():
        if d["status"] == "ok":
            if any(len(v) != len(d["geometry"]["stitches"]) for v in plans.values()):
                raise ValueError("Missing operation")
            solutions = solve(d, plans)
        else:
            solutions = {m: {"status": "generation_rejected"} for m in plans}
        record_json(path, {**meta, "rules": plans, "solutions": solutions})
    v = read(path)
    if (
        any(v[k] != z for k, z in meta.items())
        or v["rules"] != plans
        or set(v["solutions"]) != set(ARMS)
    ):
        raise ValueError("Changed projection")
    return path.name, digest(path)


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, pred, base, draw, out, first, workers
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    heads, small = load(fit, cfg, plain, relations)
    pm = read(pred / "protocol.json")
    pf = sealed(pred, "all")
    _, bf = prior(base)
    dm, df = inputs(draw, "all", "verify_part_aux")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or (small and not first)
        or pm["small"]
        or pm["paired"] != cfg["paired"]
        or pm["helpers"] != helpers()
        or dm["base"] != digest(base / "all/done.json")
        or dm["pred"] != digest(pred / "protocol.json")
    ):
        raise ValueError("Wrong inference inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **training(),
                **signature(
                    (
                        "train_incident_rules",
                        "draw_design_pool",
                        "predict_part_aux",
                        "verify_part_aux",
                        "predict_receiver",
                        "compare_vertex_transfer",
                        "free_pair_readout",
                        "predict_anonymous",
                        "free_boundary_lengths",
                    )
                ),
            },
            "paired": cfg["paired"],
            "small": small,
            "fit": digest(fit / "done.json"),
            "inputs": [digest(t / "all/done.json") for t in (pred, base, draw)],
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    n = 8 if first else 500
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        seq = pick(checked(pred, pf, i))
        d = checked(draw, df, i)
        b = checked(base, bf, i)
        if d["pred"] != pf[f.name] or d["old"] != bf[f.name]:
            raise ValueError("Case mismatch")
        orig, _ = prior_entry(d, b)
        plans = proposals(net, x[i - 1 : i], seq, heads, orig["status"])
        tasks.append(
            (
                f,
                {"source": stamp, "rank": i, "draw": df[f.name], "path": pf[f.name]},
                orig,
                plans,
            )
        )
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, v in pool.map(project, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Lost cases")
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "pred",
        "base",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
