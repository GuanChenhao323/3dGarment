"""Generate Free drawings on each predicted graph and solve frozen sewing requests."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import (
    combine,
    encode,
    links,
    proposals,
    redraw,
    sizes,
    states,
    topology,
    trajectory,
)
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from fit_bundle_axis import load_fit
from grade_bundle_axis import make_grid
from plan_conditional_links import PILOT, private
from predict_bundle_axis import addresses
from predict_forest_amount import SOURCES as PLANS
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from repeat_typed_grade import ALL
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as control

from sewable.gen.stitch_program import compact, expand

SOURCES = {**PLANS, "forest_numbers": "predict_forest_amount"}
TYPED = ("equal", "mode", "original", "median", "local", "product", "pair")
MARGINAL = ("m_equal", "m_mode")
SPEC = Path("docs/forest-drawings.md")


def requests(v, arm, roles, numbers, bank, grid):
    equal = [0] * len(v["stitches"])
    if arm == "marginal":
        return {"m_equal": equal, "m_mode": v["mode"]}
    rules = {"equal": equal, "mode": v["mode"], "original": v["operations"]}
    slots = addresses(v, bank)
    if roles["choices"]["original"] != [j for _, j, _ in slots]:
        raise ValueError("Wrong assignment")
    for m in TYPED[3:]:
        rules[m] = [
            grid[h, j][ix][t]
            for (h, _, t), j, ix in zip(
                slots, roles["choices"]["forest"], numbers["indices"][m], strict=True
            )
        ]
    return rules


def drawing(ctx, i, v):
    net, x, cls, rec, vec = ctx
    image = x[i - 1 : i]
    t = v["actions"]
    base = render_choice(net, image, cls, rec, t, i, 1.1)["drawing"]
    if base["status"] != "ok":
        return base

    h, k, w = encode(net, image, trajectory(t)[None], torch.tensor([len(t)]))
    (features, sides), _, mask = states(h[0], k[0], w[0], t, cls)
    x0 = combine(features, sides, "paired")
    idx, nxt, *_ = links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    kind = k[0].argmax(1)
    controls = 60 * w[0, a, 2:6].sinh()
    top = topology(sizes(t), edges, len(x0))

    def draft(r):
        ratios = torch.ones(len(r), 2)
        for j, z in enumerate(r):
            if z:
                ratios[j, z[1]] = z[2] + int(z[0] == "ease")
        xy = vec["free"](x0, edges, kind[a], controls, ratios, False, top)[0]
        if not torch.isfinite(xy).all():
            raise ValueError("Nonfinite Free output")
        return redraw(
            base["geometry"], t, kind.tolist(), w[0], mask, (xy / 120).asinh()
        )

    d = draft([0] * len(v["stitches"]))
    if i in PILOT and draft(v["operations"]) != d:
        raise ValueError("Program influenced Free")
    if (
        i in PILOT
        and proposals(net, image, t, vec, cls, base, [0] * len(v["stitches"]))["free"][
            "drawing"
        ]
        != d
    ):
        raise ValueError("Different Free implementation")
    if d["status"] == "ok" and d["geometry"]["stitches"] != v["stitches"]:
        raise ValueError("Changed stitching")
    return d


def generate(ctx, i, src, model, grid):
    a, b, roles, numbers = src
    drafts = []
    cases = []
    cache = {}
    previous = {}
    runs = {}
    for s in ALL:
        plans = a["plans"] if s == ALL[0] else b["plans"][s]
        index = {}
        for arm in ("typed", "marginal"):
            v = plans[arm]
            k = compact(v["actions"])
            if k not in cache:
                cache[k] = len(drafts)
                drafts.append(drawing(ctx, i, v))
            u = cache[k]
            d = drafts[u]
            for m, rules in requests(
                v, arm, roles["runs"][s], numbers["runs"][s], model, grid
            ).items():
                key = u, compact(rules)
                if key not in previous:
                    if d["status"] == "ok":
                        expand(d["geometry"], rules)
                        sol = solve(d, {"independent": rules})["independent"]
                    else:
                        sol = {"status": "generation_rejected"}
                    previous[key] = len(cases)
                    cases.append({"draft": u, "rules": rules, "solution": sol})
                index[m] = previous[key]
        runs[s] = index
    return {"drawings": drafts, "entries": cases, "runs": runs}


def batch(out, meta, first, reader, replay=False):
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    spec = digest(out / "protocol.json")
    part = "first" if first else "all"
    existing = None if first else inputs(out, "first", Path(meta["code_name"]).stem)[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        p = out / name
        if not p.exists() or replay:
            row = {"rank": i, "source": spec, **reader(i)}
            if replay:
                if compact(row) != compact(read(p)):
                    raise ValueError("Replay differs")
            else:
                record_json(p, row)
        saved[name] = digest(p)
        checked(out, saved, i)
        if existing and i in PILOT and existing[name] != saved[name]:
            raise ValueError("Pilot changed")
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, saved)
    print(digest(out / part / "done.json"), flush=True)


@torch.no_grad()
def run(features, data, serial, plain, relations, fit, prior, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    ctx = net, x, heads(relations, plain, cfg), recv["independent"], vec
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    numbers = src["forest_numbers"][0]
    bank = root / "typed_fit/all/done.json"
    if (
        short
        or small
        or cfg["paired"] != numbers["paired"]
        or digest(bank) != src["forest_draw"][0]["base"]
        or any(hashes[k] != numbers["origin"][k] for k in PLANS)
        or numbers["fit"] != digest(root / "axis_fit/full.json")
    ):
        raise ValueError("Changed inputs")
    model = read(bank)
    grid = make_grid(model["bank"], load_fit(root, data, cfg))
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "draw_panel_vectors",
                "draw_prefix_beam",
                "predict_receiver",
                "free_pair_readout",
                "train_panel_vectors",
                "train_pair_readout",
                "fit_bundle_axis",
                "grade_bundle_axis",
                "predict_bundle_axis",
                "direct_gather_mode",
            )
        ),
        "spec": digest(SPEC),
        "origin": hashes,
        "paired": cfg["paired"],
        "weights": [digest(p / "done.json") for p in (plain, relations, fit, prior)],
    }

    def read_case(i):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        rows = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(rows[-1]["input"][k] != sig[k] for k in PLANS):
            raise ValueError("Different decisions")
        return {"input": sig, **generate(ctx, i, rows, model, grid)}

    batch(root / "forest_patterns", meta, first, read_case, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "root",
    ):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
