"""Choose balanced panel edits by image-conditioned multiset intersection."""

import argparse
from collections import Counter
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated
from audit_realized_graphs import named
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_port_components import collect, footprint
from draw_port_stream import checked
from paired_program_peers import archive
from panel_inventory import inventories, load
from plan_typed_links import attach
from predict_port_rank import FROZEN
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from scipy.sparse import csr_matrix
from seam_fragments import signature
from train_pair_readout import backbone
from train_typed_links import Slots, pool
from visual_gather_votes import FEATURES, PAIRING, features, weights

from sewable.gen.stitch_program import compact

PLAN = Path("docs/inventory-generation.md")
BANK = "89a0e4d644ad62ca10e4adf3bd332ae48306e6b4795c84e5571a5b22f041bafe"
MODES = ("sewn_order", "sewn_donor", "named_sewn_order", "named_sewn_donor")
METHODS = ("base", "anonymous", "structure", "named", "prior", "shift")


def lift(row):
    if not row:
        raise ValueError("No panels")
    return [(v, j) for v, n in Counter(row).items() for j in range(n)]


class Readout:
    def __init__(self, rows, tokens, alpha):
        self.tokens = tokens
        self.cols = {}
        i, j, data = [], [], []
        for a, bag in enumerate(rows):
            for item in lift(bag):
                i.append(a)
                j.append(self.cols.setdefault(item, len(self.cols)))
                data.append(1 / sqrt(len(bag)))
        x = csr_matrix((data, (i, j)), shape=(len(rows), len(self.cols)))
        if not np.allclose(x.multiply(x).sum(axis=1), 1):
            raise ValueError("Unnormalized inventory")
        self.pred = (x.T @ alpha).T.copy()

    def score(self, values, i):
        ids = [self.tokens.get(v, -1) for v in values]
        cols = [self.cols[k] for k in lift(ids) if k in self.cols]
        return self.pred[i, cols].sum() / sqrt(len(ids))


def evaluate(plan, models, i):
    bags = inventories(annotated(named(plan), ops=plan["operations"]))

    def part(mode, r):
        return models[mode].score(bags[mode], r)

    def both(r, prefix=""):
        return float(
            (part(prefix + "sewn_order", r) + part(prefix + "sewn_donor", r)) / 2
        )

    return {
        "anonymous": both(i),
        "structure": float(part("sewn_order", i)),
        "named": both(i, "named_"),
        "prior": both(-1),
        "shift": both((i + 250) % 500),
    }


def pair_edits(ranked):
    for x, y in combinations(ranked[:8], 2):
        if {k for k, _ in x}.isdisjoint(k for k, _ in y):
            yield tuple(sorted((*x, *y)))


def choose(plans):
    return {
        "base": 0,
        **{
            m: min(
                range(len(plans)),
                key=lambda j: (-plans[j]["scores"][m], j != 0, plans[j]["cost"], j),
            )
            for m in METHODS[1:]
        },
    }


def generate(i, source, dec, ports, neighbors, raw, merged, bank, models):
    v = source["plans"][0]
    base = dec.offsets[:-1] + v["picks"]
    parts, _, _ = collect(base, neighbors, dec, ports)
    fine, broad = dec.costs(merged)
    glob = slice(len(dec.keys), dec.start)
    limits = dec.A[glob].toarray()

    def apply(e):
        v = base.copy()
        for g, j in e:
            v[g] = j
        return v

    def legal(e):
        ids = apply(e)
        totals = limits[:, ids].sum(1)
        return (
            np.any(dec.classes[ids] != dec.classes[base])
            and np.all(totals >= dec.lo[glob])
            and np.all(totals <= dec.hi[glob])
        )

    def price(e):
        groups, ids = np.array(e).T
        return float((fine[ids] - fine[base[groups]]).sum())

    singles = sorted((e for e in parts if legal(e)), key=lambda e: (price(e), e))
    if len(singles) != source["stats"]["local_ok"]:
        raise ValueError("Changed proposal count")
    doubles = sorted({e for e in pair_edits(singles) if legal(e)} - set(singles))
    replay = {
        tuple(map(tuple, source["records"][j].get("diff", []))): source["plans"][j]
        for j in source["menus"]["sum"]
    }
    results = []
    for t, pieces in enumerate(([()], singles, doubles)):
        for e in pieces:
            z = attach(dec, dec.unpack(apply(e), fine, broad), bank, raw)
            if e in replay:
                prior = replay.pop(e)
                if any(
                    compact(prior[k]) != compact(z[k])
                    for k in ("slots", "operations", "mode", "actions")
                ):
                    raise ValueError("Changed original drawing")
            results.append(
                {
                    "edit": e,
                    "pieces": t,
                    "cost": price(e) if e else 0.0,
                    "scores": evaluate(z, models, i - 1),
                    **{k: z[k] for k in ("slots", "actions", "operations")},
                }
            )
    if replay:
        raise ValueError("Failed to reproduce single-edit menu")
    return {
        "plans": results,
        "choice": choose(results),
        "singles": len(singles),
        "doubles": len(doubles),
    }


@torch.no_grad()
def run(feat, data, serial, plain, paired, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, q, cfg = backbone(feat, data, serial, plain, "val")
    src = root / "port_components"
    meta, files = inputs(src, "all", "draw_port_components")
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if (
        digest(src / "all/done.json") != FROZEN
        or meta["fit"] != digest(fit / "done.json")
        or not cfg["paired"]
        == meta["paired"]
        == PAIRING
        == digest(paired / "paired.json")
        or digest(root / "panel_inventory/all/done.json") != BANK
    ):
        raise ValueError("Changed proposal source")
    lib = load(paired, root)
    keys, vocab, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([keys, vocab]) != compact([m["keys"], m["vocab"]]):
        raise ValueError("Training dictionary mismatch")
    dec = Search(keys, vocab)
    ports = footprint(dec)
    net = Slots(q.size(1), [range(v) for v in m["width"]])
    file = fit / "typed.pt"
    if digest(file) != m["fits"]["typed"]["hash"]:
        raise ValueError("Different model")
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    net.eval()
    z = torch.cat([net.net(q[:112]), net.net(q[112:])])
    merged = pool(z, torch.tensor(m["parent"]), len(m["bank"])).numpy()
    x, test = features(feat)
    alpha = weights(x, test)
    if not np.allclose(alpha.sum(0), 1) or not np.isfinite(alpha).all():
        raise ValueError("Invalid weights")
    alpha = np.column_stack([alpha, np.full(len(x), 1 / len(x))])
    models = {k: Readout(lib["rows"][k], lib["tokens"][k], alpha) for k in MODES}
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "origin": FROZEN,
        "features": FEATURES,
        "bank": BANK,
        "fit": meta["fit"],
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "draw_port_components",
                    "audit_realized_graphs",
                    "audit_ordered_instructions",
                    "panel_inventory",
                    "paired_program_peers",
                    "visual_gather_votes",
                    "predict_port_rank",
                )
            ),
        },
    }

    def one(i, name):
        row = checked(src, files, i)
        return {
            "input": files[name],
            **generate(
                i,
                row["runs"]["typed"],
                dec,
                ports,
                y.numpy()[row["neighbors"]],
                z[i - 1].numpy(),
                merged[i - 1],
                m["bank"],
                models,
            ),
        }

    out = root / "inventory_plans"
    rows = archive(out, stamp, first, one)
    print(
        "candidates",
        sum(len(r["plans"]) for r in rows),
        "changed",
        sum(bool(r["choice"]["anonymous"]) for r in rows),
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
