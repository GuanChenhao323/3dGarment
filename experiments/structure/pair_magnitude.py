"""Factor the two material length goals at each generated stitch into direction and norm."""

import argparse
from pathlib import Path

import draw_cone as engine
import numpy as np
import torch

from experiments.structure import screen_projected_closure as screen

prior = screen.prior
old = screen.old
model = screen.model
base = prior.base
STUDY = "pair_magnitude_checked"
SPEC = Path("docs/pair-magnitude.md")
ARCHIVES = {
    **base.ARCHIVES,
    prior.STUDY: screen.ORIGINAL,
    "gather_separation": "0e9a7c30129165ff8e3644728fefc0b6f9e2da79583f75ab4313dd15ec7d83ef",
}
ARMS = ("predicted", "direction", "magnitude", "both", "global", "project")
PAIRS = (
    ("both", "direction"),
    ("both", "global"),
    ("direction", "predicted"),
    ("magnitude", "predicted"),
    ("both", "magnitude"),
    ("project", "predicted"),
    ("both", "project"),
)
FIELDS = ("valid", "cut_ok", "length_ok", "located", "combined")


def goals(before, rules, ray, material):
    original = engine.targets(before, rules)
    if ray.shape != original.shape or material.shape != original.shape:
        raise ValueError("Different pairs")
    norm = original.norm(dim=1, keepdim=True)
    target = material.norm(dim=1, keepdim=True)
    # Only the joint magnitude is used. One reference edge can be zero
    # without making its pair's magnitude zero or its direction undefined.
    if torch.any(material < 0) or any(
        not torch.isfinite(z).all() or torch.any(z <= 0) for z in (norm, ray, target)
    ):
        raise ValueError("Degenerate length")
    direction = ray / ray.norm(dim=1, keepdim=True)
    return {
        "predicted": original,
        "direction": direction * norm,
        "magnitude": original * (target / norm),
        "both": direction * target,
        "global": direction * norm * (target.norm() / norm.norm()),
        "project": engine.project(before, ray),
    }


def transfer(stitches, m, truth, gt):
    rays = []
    material = []
    seen = set()
    for a, b, _ in stitches:
        u, v = m[tuple(a)], m[tuple(b)]
        key = base.pair(u, v)
        kind, donor, r, _ = truth[key]
        if key in seen or donor not in (u, v):
            raise ValueError("Duplicate or incorrect seam")
        seen.add(key)
        factors = [1.0, 1.0]
        if kind == "gather":
            factors[int(v == donor)] = r
        rays.append(factors)
        material.append([gt.edge(e).length() for e in (u, v)])
    if seen != set(truth):
        raise ValueError("Lost target")
    return torch.tensor(rays), torch.tensor(material)


def builder(net, image, t, draft):
    # Same image predictions, local parameterization and arithmetic as draw_cone.
    _, k, v = engine.encode(
        net, image, engine.trajectory(t)[None], torch.tensor([len(t)])
    )
    idx, nxt, _, _, _, mask = engine.links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    start = torch.tensor(draft["start"])
    vectors = torch.tensor(draft["vectors"])
    top = engine.topology(engine.sizes(t), edges, len(start))

    def draw(goal):
        xy = engine.construct(vectors, start, edges, kind[a], controls, goal, top)
        return engine.redraw(
            draft["drawing"]["geometry"],
            t,
            kind.tolist(),
            v[0],
            mask,
            (xy / 120).asinh(),
        )

    return draw


def flags(z):
    if z is None:
        return dict.fromkeys(FIELDS, 0)
    loc = int(z["rms"] <= 20.00000001)
    cut = int(not z["cut"])
    length = int(not z["bad"])
    return {
        "valid": 1,
        "cut_ok": cut,
        "length_ok": length,
        "located": loc,
        "combined": cut * length * loc,
    }


def evaluate(net, image, items, sig, ref):
    plans, raw, loc, sep = items
    if raw["input"] != sig[0] or sep["input"][0] != sig[2] or sep["input"][2] != sig[1]:
        raise ValueError("Unpaired inputs")
    row = {
        "zero_sides": 0,
        **{k: loc[k] for k in ("key", "unseen", "novel")},
        "separated": int(sep["group"] == "separated"),
        "eligible": sep["order"],
        "scores": {},
        "entries": {},
    }
    if bool(loc["scores"]) != bool(row["eligible"]):
        raise ValueError("Eligibility drift")
    if not row["eligible"]:
        row["scores"] = {k: flags(None) for k in ARMS}
        return row
    selected = raw["drawings"][raw["owners"]["joint"]]
    entry = selected["entries"]["separate"]
    draft = selected["free"]
    before = torch.tensor(draft["before"])
    draw = builder(net, image, plans["plans"]["joint"]["actions"], draft)
    if draw(before) != draft["drawing"]:
        raise ValueError("Changed original Free")
    m = {tuple(a): tuple(b) for a, b in loc["addresses"]}
    gt, decl = base.reference(ref)
    truth = base.expected(gt, decl)
    ray, material = transfer(draft["drawing"]["geometry"]["stitches"], m, truth, gt)
    row["zero_sides"] = int((material == 0).sum())
    cache = {}
    for k, goal in goals(before, entry["rules"], ray, material).items():
        key = goal.numpy().tobytes()
        if key in cache:
            owner = cache[key]
            row["entries"][k] = {"owner": owner}
            row["scores"][k] = row["scores"][owner]
            continue
        cache[key] = k
        d = draw(goal)
        p = screen.src.radius.geometry(d)
        z = screen.measure(p, m, gt, truth) if p is not None else None
        if k == "predicted":
            if d != entry["drawing"]:
                raise ValueError("Original prediction changed")
            screen.check(z, loc["scores"][k])
        row["scores"][k] = flags(z)
        row["entries"][k] = {"goal": goal.tolist(), "drawing": d, "result": z}
    return row


def decision(z):
    both, di, glob, p = [z[k] for k in ("both", "direction", "global", "predicted")]
    size = (
        both["combined"] - di["combined"] >= 10
        and both["combined"] - glob["combined"] >= 5
        and both["located"] > max(di["located"], glob["located"])
    )
    role = di["combined"] - p["combined"] >= 5
    return {
        "scale_first": int(size),
        "direction_first": int(not size and role),
        "inspect": int(not size and not role),
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing inputs")
    totals = []
    effects = []
    for group, n, count in (
        ("all", 500, 301),
        ("separated", 296, 143),
        ("unseen", 111, 29),
        ("novel", 42, 4),
    ):
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n or sum(r["eligible"] for r in seq) != count:
            raise ValueError("Wrong denominator")
        sums = {
            k: {f: sum(r["scores"][k][f] for r in seq) for f in FIELDS} for k in ARMS
        }
        expected = {
            "all": (84, 60),
            "separated": (22, 1),
            "unseen": (4, 1),
            "novel": (0, 0),
        }
        ctrl = sums["predicted"]
        if (ctrl["located"], ctrl["combined"]) != expected[group] or ctrl[
            "valid"
        ] != count:
            raise ValueError("Baseline drift")
        for arm, z in sums.items():
            totals.append(
                {
                    "group": group,
                    "n": n,
                    "eligible": count,
                    "arm": arm,
                    "rejected": count - z["valid"],
                    **z,
                }
            )
        if group == "separated":
            gate = decision(sums)
        for f in ("combined", "located"):
            dif = np.array(
                [[r["scores"][a][f] - r["scores"][b][f] for a, b in PAIRS] for r in seq]
            )
            bounds = prior.interval(dif)
            clusters = prior.cluster([r["key"] for r in seq], dif.tolist())
            for (a, b), v, (mean, lo, hi), z in zip(
                PAIRS, dif.T, bounds, clusters, strict=True
            ):
                if mean != z["delta_ppm"] or int(v.sum()) != sums[a][f] - sums[b][f]:
                    raise ValueError("Wrong delta")
                effects.append(
                    {
                        "group": group,
                        "metric": f,
                        "arm": a,
                        "control": b,
                        "gain": int((v == 1).sum()),
                        "loss": int((v == -1).sum()),
                        "delta_ppm": int(mean),
                        "lo": int(lo),
                        "hi": int(hi),
                        "orders": z["groups"],
                        "cluster_lo": z["lo_ppm"],
                        "cluster_hi": z["hi_ppm"],
                    }
                )
    return {
        "pair_magnitude_counts.csv": totals,
        "pair_magnitude_pairs.csv": effects,
        "pair_magnitude_gate.csv": [gate],
    }


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = engine.backbone(features, data, serial, plain, "val")
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    tag = old.read(root / prior.STUDY / "protocol.json")
    if (
        len(x) != 500
        or tag["refs"] != old.digest(refs)
        or cfg["paired"] != tag["paired"]
        or tag["paired"] != old.digest(paired / "paired.json")
    ):
        raise ValueError("Changed inputs")
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "refs": tag["refs"],
        "paired": tag["paired"],
        "plain": old.digest(plain / "done.json"),
        "modules": [old.digest(Path(m.__file__)) for m in (prior, screen, base, model)],
        "helpers": model.signature(
            (
                "draw_cone",
                "train_panel_vectors",
                "train_closed_lengths",
                "predict_stitch_vertex",
                "train_pair_readout",
                "train_stitch_vertex",
                "draw_closed_lengths",
                "cluster_plan_rules",
                "summarize_visual_mates",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = evaluate(net, x[i - 1 : i], items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 50 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
