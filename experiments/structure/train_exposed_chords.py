"""Learn paired corrections of sewn chords under two boundary contexts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import draw_joint_conditions as draw
from experiments.structure import generated_chord_support as support

vec = draw.vectors
corner = draw.train.corner
STUDY = "exposed_chord_fit"
SPEC = Path("docs/exposed-chord-training.md")
ARMS = ("teacher", "exposed")


def rows(tokens):
    sizes, stitches = support.shape(tokens)
    names = [(k, t) for k, n in sizes.items() for t in range(n)]
    keys = [u for a, b, _ in stitches for u in (a, b)]
    return keys, {k: i for i, k in enumerate(names)}


def transport(source, target, mapping, labels):
    """Reorder the stitches and swap direction codes on reversed target pairs."""
    address = {x: i for i, x in enumerate(target)}
    ids = torch.tensor([address[mapping[k]] for k in source]).reshape(-1, 2)
    if sorted(ids.flatten().tolist()) != list(
        range(2 * len(labels))
    ) or not torch.equal(ids[:, 0] // 2, ids[:, 1] // 2):
        raise ValueError("One-to-one seam recovery failed")
    z = labels[ids[:, 0] // 2].clone()
    flip = ids[:, 0] % 2 == 1
    z[flip, 0] = torch.tensor([0, 2, 1, 4, 3], dtype=z.dtype)[z[flip, 0].long()]
    return z, ids.flatten().argsort()


def context(net, img, cls, tokens, rule, model):
    h, k, v = vec.encode(
        net, img, vec.trajectory(tokens)[None], torch.tensor([len(tokens)])
    )
    (base, sides), _, mask = vec.states(h[0], k[0], v[0], tokens, cls)
    x = vec.combine(base, sides, "paired")
    idx, nxt, *_ = vec.links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    ports, lookup = rows(tokens)
    if edges[:, 0].tolist() != [lookup[t] for t in ports]:
        raise ValueError("Token order mismatch")
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    top = vec.topology(vec.sizes(tokens), edges, len(x))
    features = corner.features(x, edges, kind[a], controls, rule)
    y, base, _, d, *_ = corner.predict(
        model, x, edges, kind[a], controls, rule, top, "coupled", features
    )
    z = features[edges[:, 0]].double()
    z = torch.nn.functional.normalize(torch.cat([z, torch.ones_like(z[:, :1])], 1))
    return z, d, edges, y, (base, kind, a, controls, top, mask, v[0])


def example(net, img, cls, layer, row, truth, coords, program):
    pred = row["actions"]
    if support.describe(pred, truth) != {
        k: v for k, v in row.items() if k not in ("rank", "actions")
    }:
        raise ValueError("Changed address map")
    mapping = {tuple(x): tuple(y) for x, y in row["targets"]}
    src = rows(pred)[0]
    dst = rows(truth)[0]
    idx, nxt, *_ = vec.links(truth)
    aa = idx[:, :2].flatten()
    xy = 120 * coords[:, :2].sinh()
    chords = xy[nxt[aa]] - xy[aa]
    labels = program[idx[:, 2]]
    changed, order = transport(src, dst, mapping, labels)
    result = {}
    for key, seq, r, back in (
        ("teacher", truth, labels, torch.arange(len(aa))),
        ("exposed", pred, changed, order),
    ):
        z, d, edges, *_ = context(net, img, cls, seq, r, layer)
        delta = chords.double() - d[edges[back, 0]].double()
        result[key] = (z[back], delta)
    return result


def correction(z, w):
    e = z @ w
    return e * (10 / e.norm(dim=1, keepdim=True).clamp_min(10))


def solve(z, y):
    return torch.linalg.solve(
        z.T @ z + 10 * torch.eye(z.shape[1], dtype=z.dtype), z.T @ y
    )


def fit(items):
    data = {
        k: tuple(torch.cat(t) for t in zip(*(r[k] for r in items), strict=True))
        for k in ARMS
    }
    weights = {k: solve(*data[k]) for k in ARMS}
    scores = []
    for cond, (z, y) in data.items():
        for arm in ("original", *ARMS):
            e = y if arm == "original" else y - correction(z, weights[arm])
            if not torch.isfinite(e).all():
                raise ValueError("Nonfinite chord")
            scores.append(
                {
                    "context": cond,
                    "fit": arm,
                    "n": len(items),
                    "ports": len(z),
                    "mean_um": round(1000 * float(e.norm(dim=1).mean())),
                }
            )
    return weights, scores


SOURCE = "0158ca93172a7d669e311e0b6cbcc8bab4837a2c4ee104c435276e5c07f749a8"


def stamp(root, plain, relations, prior):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": SOURCE,
        "coupled": digest(root / draw.train.STUDY / "full/done.json"),
        "fits": [digest(p / "done.json") for p in (plain, relations, prior)],
        "modules": [
            digest(Path(k.__file__)) for k in (support, draw, corner, draw.train, vec)
        ],
        "helpers": signature(
            (
                "train_panel_vectors",
                "train_pair_readout",
                "train_stitch_vertex",
                "anonymous_pattern",
                "predict_anonymous",
                "train_reachable_vertex",
                "predict_pair_readout",
            )
        ),
    }


def load(root, plain, relations, prior, receipt):
    folder = root / STUDY
    d = folder / "all"
    info = read(d / "done.json")
    if (
        digest(d / "done.json") != receipt
        or read(folder / "protocol.json") != stamp(root, plain, relations, prior)
        or info["source"] != digest(folder / "protocol.json")
        or any(digest(d / k) != v for k, v in info["files"].items())
    ):
        raise ValueError("Changed adapter")
    return {
        k: torch.from_numpy(np.load(d / (k + ".npy"), allow_pickle=False)) for k in ARMS
    }


@torch.no_grad()
def run(features, data, serial, plain, relations, prior, root, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    support.reg.private(root)
    bank = root / support.STUDY / "all"
    if (
        digest(bank / "done.json") != SOURCE
        or digest(bank / "plans.json")
        != read(bank / "done.json")["files"]["plans.json"]
        or read(bank.parent / "protocol.json")["code"] != digest(Path(support.__file__))
    ):
        raise ValueError("Plan drift")
    rows0 = read(bank / "plans.json")
    if support.tables(rows0)["chord_choice.csv"][0]["choice"] != "whole":
        raise ValueError("Insufficient support")
    net, x, cfg = vec.backbone(features, data, serial, plain, "train")
    cls = vec.classifiers(relations, plain, cfg)
    layer = draw.train.load(root, prior)["coupled"]
    if (
        any(
            digest(data / k) != read(data / "protocol.json")["files"][k]
            for k in ("shapes.npz", "program.npy")
        )
        or digest(data / "shapes.npz") != read(bank.parent / "protocol.json")["data"]
    ):
        raise ValueError("Targets changed")
    out = root / STUDY
    tag = stamp(root, plain, relations, prior)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        offsets = f["offsets"]
        tokens = f["steps"][:, 0]
        xy = torch.from_numpy(f["values"])
    program = torch.from_numpy(np.load(data / "program.npy", allow_pickle=False))
    samples = []
    for i, row in enumerate(rows0[: 1024 if full else 128]):
        if row["rank"] != i + 1:
            raise ValueError("Training order drift")
        if row["status"] != "sewn" or not row["whole"]:
            continue
        s = slice(offsets[i], offsets[i + 1])
        samples.append(
            example(
                net,
                x[i : i + 1],
                cls,
                layer,
                row,
                tokens[s].tolist(),
                xy[s],
                program[s],
            )
        )
    if len(samples) != (139 if full else 16):
        raise ValueError("Changed cohort")
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Training drift")
    for part, items in (
        [("first", samples[:16]), ("all", samples)] if full else [("first", samples)]
    ):
        weights, scores = fit(items)
        d = out / part
        write = not published and (not full or part == "all")
        files = {}
        if write:
            d.mkdir(exist_ok=True)
        for k, v in weights.items():
            f = d / (k + ".npy")
            if write and not f.exists():
                np.save(f, v.numpy(), allow_pickle=False)
            if not np.array_equal(v.numpy(), np.load(f, allow_pickle=False)):
                raise ValueError("Fit drift")
            files[f.name] = digest(f)
        f = d / "chord_fit.csv"
        table = render(scores)
        if write and not f.exists():
            f.write_bytes(table)
        if (
            f.read_bytes() != table
            or published
            and part == "all"
            and Path("reports", f.name).read_bytes() != table
        ):
            raise ValueError("Score drift")
        files[f.name] = digest(f)
        done = {"source": digest(out / "protocol.json"), "files": files}
        if write:
            record_json(d / "done.json", done)
        if read(d / "done.json") != done:
            raise ValueError("Manifest drift")
        print(part, digest(d / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "prior", "root"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
