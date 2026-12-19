"""Seal tied and independent programs on nine original autonomous plans."""

import argparse
from pathlib import Path

import torch
from audit_ordered_amounts import inventory
from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from grade_interval_neighbors import SEALED
from local_choices import FROZEN
from plan_conditional_links import private
from predict_bundle_axis import addresses
from predict_interval_neighbors import ALL, ARMS, load_models
from predict_stitch_program import digest, read
from seam_fragments import signature
from tied_bundles import (
    POLICIES,
    cliques,
    common,
    emit,
    local,
    optimum,
    ranges,
    relations,
)
from train_interval_neighbors import slices
from train_pair_readout import backbone

SPEC = Path("docs/tied-bundles.md")
LINKS = "edf84527e0a9a7cee5b6061e0114bfa722f809a5a774e4632aca974860989e59"
SOURCES = {
    "typed_draw": "plan_typed_links",
    "typed_repeat_draw": "repeat_typed_draw",
    "interval_predictions": "predict_interval_neighbors",
}


def plans(a, b):
    return {
        k + "_" + s: (a["plans"] if s == ALL[0] else b["plans"][s])[k]
        for s in ALL
        for k in ARMS
    }


@torch.no_grad()
def run(features, data, serial, plain, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, train = backbone(features, data, serial, plain, "train")
    _, q, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    origins = {k: digest(root / k / "all/done.json") for k in src}
    fit = root / "typed_fit/all/done.json"
    m = read(fit)
    t, emb, fits = load_models(root, data, train, x, q, m)
    alias = root / "bundle_alias"
    info, index = inputs(alias, "all", "bundle_alias")
    path = alias / "all_links.json"
    blind = src["interval_predictions"][0]
    if (
        tuple(origins.values()) != (*FROZEN, SEALED)
        or fits != blind["fits"]
        or not cfg["paired"] == train["paired"] == blind["paired"]
        or digest(fit) != src["typed_draw"][0]["fit"]
        or info["origin"] != digest(root / "interval_metric/protocol.json")
        or digest(alias / "all/done.json") != LINKS
        or digest(path) != index[path.name]
    ):
        raise ValueError("Changed input")
    links = sorted(read(path)["links"], key=lambda z: (-z[2], z[0], z[1]))
    obs = dict(slices(t))
    opts = inventory(m, load_fit(root, data, cfg))
    domains = ranges(opts, m)
    mapping = relations(links)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "origin": origins,
        "links": LINKS,
        "fits": fits,
        "paired": cfg["paired"],
        "helpers": signature(
            (
                *SOURCES.values(),
                "bundle_alias",
                "tied_bundles",
                "train_interval_neighbors",
                "grade_interval_neighbors",
                "draw_forest_programs",
                "predict_bundle_axis",
                "audit_ordered_amounts",
                "fit_bundle_axis",
                "direct_gather_mode",
                "train_pair_readout",
            )
        ),
    }

    def one(i):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        a, b, pred = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if b["input"] != ids["typed_draw"] or any(
            pred["input"][k] != ids[k] for k in ("typed_draw", "typed_repeat_draw")
        ):
            raise ValueError("Unpaired designs")
        results = {}
        cache = {}
        groups = {}
        stored = []
        for key, v in plans(a, b).items():
            base = pred["runs"][key]["joint"]
            orig = pred["runs"][key]["original"]
            slots = addresses({**v, "operations": orig}, m)
            tied = cliques({h for h, _, _ in slots}, links, mapping, domains)
            locations = {}
            refs = []
            for group in tied:
                if group not in groups:
                    for h in group:
                        if h not in cache:
                            cache[h] = local(h, obs[h], i - 1, emb["joint"], domains, m)
                    states = common(group, mapping, domains)
                    values = optimum(group, states, cache, domains)
                    groups[group] = len(stored)
                    stored.append(
                        {
                            "members": list(group),
                            "states": [list(z[0]) for z in states],
                            "choices": values,
                            "variable": [
                                [
                                    int(bool(domains[h, j][0]))
                                    for h, j in zip(group, labels, strict=True)
                                ]
                                for labels, _, _ in states
                            ],
                        }
                    )
                ix = groups[group]
                refs.append(ix)
                for position, h in enumerate(group):
                    locations[h] = (ix, position)
            codes = {k: list(base) for k in POLICIES}
            for pos, (h, _, slot) in enumerate(slots):
                if h in locations:
                    index, j = locations[h]
                    for k in POLICIES:
                        label, value = stored[index]["choices"][k][j]
                        codes[k][pos] = emit(h, label, slot, value, opts, m)
            if codes["independent"] != base:
                raise ValueError("Independent interval replay failed")
            results[key] = {"groups": refs, "codes": codes}
        return {"input": ids, "groups": stored, "runs": results}

    batch(root / "tied_predictions", meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
