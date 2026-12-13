"""Blindly place vertices using paired length proposals and seal both projections."""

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
from predict_pair_readout import heads as classifiers
from predict_part_aux import helpers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_closed_lengths import helpers as training
from train_closed_lengths import load
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

ARMS = ("free", "late", "linked")


def factors(rules):
    ratio = torch.ones(len(rules), 2)
    for i, t in enumerate(rules):
        if t:
            if t[0] != "gather" or t[1] not in (0, 1) or t[2] < 1.1:
                raise ValueError("Unexpected policy")
            ratio[i, t[1]] = t[2]
    return ratio


def proposals(net, image, seq, models, heads, orig, rules):
    if orig["status"] != "ok":
        if seq is not None and "geometry" in orig:
            raise ValueError("Need fallback before vertex update")
        return {m: {"drawing": orig} for m in ARMS}
    h, k, v = encode(net, image, trajectory(seq)[None], torch.tensor([len(seq)]))
    (base, sides), _, mask = states(h[0], k[0], v[0], seq, heads)
    x = combine(base, sides, "paired")
    idx, nxt, *_ = links(seq)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    ratio = factors(rules)
    if not len(ratio) == len(idx) == len(orig["geometry"]["stitches"]):
        raise ValueError("Incomplete plan")
    result = {}
    for m in ARMS:
        head = models["free" if m == "late" else m]
        xy, start, goal, before, after = head(
            x, edges, kind[a], controls, ratio, m != "free"
        )
        shift = float((xy - start).abs().sum(1).max())
        if shift > 10.0002 or not torch.isfinite(goal).all():
            raise ValueError("Invalid vertex update")
        d = redraw(orig["geometry"], seq, kind.tolist(), v[0], mask, (xy / 120).asinh())
        result[m] = {
            "drawing": d,
            "start": start.tolist(),
            "goal": goal.tolist(),
            "before": before.tolist(),
            "after": after.tolist(),
            "shift_um": round(1000 * shift),
        }
    if result["free"]["start"] != result["late"]["start"]:
        raise ValueError("Different drafts")
    return result


def project(task):
    path, meta, drafts, rules = task
    if not path.exists():
        answers = {}
        for m, z in drafts.items():
            sol = solve(z["drawing"], {"equal": [0] * len(rules), "independent": rules})
            answers[m] = {k: sol[k] for k in ("equal", "independent")}
        record_json(
            path, {**meta, "rules": rules, "drafts": drafts, "solutions": answers}
        )
    v = read(path)
    if (
        any(v[k] != z for k, z in meta.items())
        or v["rules"] != rules
        or v["drafts"] != drafts
        or set(v["solutions"]) != set(ARMS)
    ):
        raise ValueError("Changed projection")
    return path.name, digest(path)


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    folder,
    pred,
    base,
    draw,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    models, small = load(folder, cfg, plain, relations, fit)
    heads = classifiers(relations, plain, cfg)
    pm = read(pred / "protocol.json")
    pf = sealed(pred, "all")
    _, bf = prior(base)
    dm, df = inputs(draw, "all", "verify_part_aux")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or (small and not first)
        or (not small and dm["fit"] != digest(fit / "done.json"))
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
                        "train_closed_lengths",
                        "predict_stitch_vertex",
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
            "fit": digest(folder / "done.json"),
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
        orig, rules = prior_entry(d, b)
        plans = proposals(net, x[i - 1 : i], seq, models, heads, orig, rules)
        tasks.append(
            (
                f,
                {"source": stamp, "rank": i, "draw": df[f.name], "path": pf[f.name]},
                plans,
                rules,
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
        "folder",
        "pred",
        "base",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
