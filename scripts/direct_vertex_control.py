"""Complete the direct-residual control, then cross both coordinate heads with identical predicted policies."""

import argparse
from pathlib import Path

import torch
from draw_port_stream import archive, checked
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_reachable_vertex import models, sources
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from solve_joint_runs import solve
from solve_stitch_vertex import RULES
from train_anonymous import batches
from train_pair_readout import backbone, encode
from train_reachable_vertex import MODES, fit, prepare
from train_remaining_counts import order_hash
from train_stitch_vertex import Vertex, combine, features, helpers

from sewable.gen.stitch_program import compact

ARMS = ("direct", "measured_direct")


def measured_inputs(cache):
    """Both label slots point at the measured targets. No other tensors are changed."""
    if MODES["direct"] != (1, 0.0):
        raise ValueError("Unexpected training objective")
    return [(*r[:5], r[5][:, :1, :].expand(-1, 2, -1)) for r in cache]


def signatures():
    return {
        **helpers(),
        **sources(),
        **signature(
            ("predict_reachable_vertex", "solve_joint_runs", "solve_stitch_vertex")
        ),
    }


def train(images, data, serial, plain, relations, original, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(images, data, serial, plain, "train")
    _, tiny = models(original, plain, relations, cfg)
    if tiny != small:
        raise ValueError("Wrong recipe")
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    if orders != read(original / "protocol.json")["orders"]:
        raise ValueError("Different schedule")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": signatures(),
            "original": digest(original / "done.json"),
            "orders": orders,
            "small": small,
            "label": "measured_direct",
        },
    )
    fit(measured_inputs(cache), offsets, orders, out, "direct")
    history = read(out / "direct.json")["history"]
    previous = read(original / "direct.json")["history"]
    if [(r["steps"], r["seams"]) for r in history] != [
        (r["steps"], r["seams"]) for r in previous
    ]:
        raise ValueError("Unmatched supervision count")
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(out / "direct.json"),
        },
    )
    print("complete", len(cache), flush=True)


def load(fitdir, original):
    meta = read(fitdir / "protocol.json")
    seal = read(fitdir / "done.json")
    proof = read(fitdir / "direct.json")
    file = fitdir / "direct.pt"
    if (
        meta["code"] != digest(Path(__file__))
        or meta["sources"] != signatures()
        or meta["original"] != digest(original / "done.json")
        or meta["label"] != "measured_direct"
        or seal["source"] != digest(fitdir / "protocol.json")
        or seal["weights"] != digest(fitdir / "direct.json")
        or proof["source"] != seal["source"]
        or proof["weights"] != digest(file)
        or len(proof["history"]) != len(meta["orders"])
    ):
        raise ValueError("Stale measured control")
    net = Vertex()
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return net.eval()


def project(d, rules):
    if d["status"] != "ok":
        return {k: {"status": "generation_rejected"} for k in RULES}
    return solve(d["geometry"], rules)


@torch.no_grad()
def predict(
    images,
    data,
    serial,
    plain,
    relations,
    blind,
    old,
    original,
    prev,
    fitdir,
    out,
    first,
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(images, data, serial, plain, "val")
    controls, tiny = models(original, plain, relations, cfg)
    new = load(fitdir, original)
    labels = heads(relations, plain, cfg)
    meta, files = archive(old, "predict_stitch_vertex")
    # The first eight designs are a replay with full weights. Pilot training only validates the fit.
    spec, pf = archive(prev, "predict_reachable_vertex")
    if (
        tiny
        or spec["small"]
        or spec["fit"] != digest(original / "done.json")
        or spec["vertex"] != digest(old / "all/done.json")
        or meta["blind"] != digest(blind / "done.json")
        or meta["paired"] != cfg["paired"]
        or len(x) != 500
    ):
        raise ValueError("Changed control")
    verify(blind, BLIND)
    paths = read(blind / "prefix/paths.json")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": signatures(),
            "fit": digest(fitdir / "done.json"),
            "prev": digest(prev / "all/done.json"),
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    proof = {}
    n = 8 if first else 500
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        a = checked(old, files, i)
        prevrow = checked(prev, pf, i)
        if prevrow["vertex"] != files[name]:
            raise ValueError("Wrong prefix")
        path = out / name
        if not path.exists():
            tokens = paths[i - 1]["actions"]
            h, k, v = encode(
                net, x[i - 1 : i], trajectory(tokens)[None], torch.tensor([len(tokens)])
            )
            (base, sides), _, mask = features(h[0], k[0], v[0], tokens, labels)
            z = combine(base, sides, "paired")
            row = {"rank": i, "source": stamp, "previous": pf[name]}
            for m, layer in zip(ARMS, (controls["direct"], new), strict=True):
                d = redraw(
                    a["prefix"]["geometry"],
                    tokens,
                    k[0].argmax(1).tolist(),
                    v[0],
                    mask,
                    layer(z),
                )
                ev = project(d, a["rules"])
                if m == "direct" and (
                    d != prevrow[m]["drawing"]
                    or compact(ev["program"]) != compact(prevrow[m]["solution"])
                ):
                    raise ValueError("Cannot reproduce original program projection")
                row[m] = {"drawing": d, "solutions": ev}
            record_json(path, row)
        r = read(path)
        if r["source"] != stamp or r["previous"] != pf[name] or r["rank"] != i:
            raise ValueError("Changed prediction")
        proof[name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    record_json(folder / "done.json", {"source": stamp, "files": proof})
    print("complete", len(proof), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(required=True)
    for fn, paths, flag in (
        (train, ("original", "out"), "--small"),
        (predict, ("blind", "old", "original", "prev", "fitdir", "out"), "--first"),
    ):
        sub = commands.add_parser(fn.__name__)
        for k in ("images", "data", "serial", "plain", "relations", *paths):
            sub.add_argument(k, type=Path)
        sub.add_argument(flag, action="store_true")
        sub.set_defaults(fn=fn)
    args = vars(ap.parse_args())
    args.pop("fn")(**args)
