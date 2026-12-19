"""Transfer a balanced connected subset of choices from a nearby training design."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from decode_boundary_bundles import covered
from draw_forest_programs import batch
from draw_port_stream import checked
from local_choices import FROZEN
from plan_conditional_links import private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from seam_fragments import signature
from torch.nn.functional import normalize
from train_pair_readout import backbone
from train_typed_links import ARMS, Slots, pool, protocol

from sewable.gen.stitch_program import compact

SPEC = Path("docs/port-components.md")
BLIND = ("base", "score", "whole", "vote", "shift")
POOLS = ("score", "sum", "mean", "whole")


def footprint(dec):
    table = []
    for k, opts in zip(dec.keys, dec.vocab, strict=True):
        for v in opts:
            ports = covered(k, v)
            if len(ports) != len(set(ports)):
                raise ValueError("Duplicate port")
            table.append(frozenset(ports))
    return table


def components(base, other, ports, panels):
    """Group switches by the port equations in which their coefficients change."""
    changes = tuple((int(g), int(other[g])) for g in np.flatnonzero(base != other))
    if not changes:
        return (), []
    adj = {g: set() for g, _ in changes}
    terms = defaultdict(list)
    for g, j in changes:
        a, b = ports[base[g]], ports[j]
        for p in a ^ b:
            terms[p].append((g, (1 if panels[g] else -1) * (1 if p in b else -1)))
    for values in terms.values():
        if len(values) != 2 or sum(z for _, z in values):
            raise ValueError("Not a balanced switch")
        (a, _), (b, _) = values
        adj[a].add(b)
        adj[b].add(a)
    pieces = []
    for g, _ in changes:
        if g not in adj:
            continue
        queue = [g]
        groups = []
        while queue:
            u = queue.pop()
            if u in adj:
                groups.append((u, int(other[u])))
                queue.extend(adj.pop(u))
        pieces.append(tuple(sorted(groups)))
    return changes, pieces


def collect(base, donors, dec, ports):
    parts = set()
    whole = set()
    counts = Counter()
    for row in donors:
        change, edits = components(base, row, ports, dec.panels)
        if not change:
            counts["same"] += 1
            continue
        whole.add(change)
        parts.update(edits)
        counts["events"] += len(edits)
    counts.update(parts=len(parts), whole=len(whole))
    return parts, whole, counts


def choose(options, method, width):
    # Rows contain the local replacement and the changed named graph signature.
    keep = []
    seen = set()
    for i in sorted(
        options, key=lambda j: (-options[j][method], -options[j]["sum"], j)
    ):
        z = options[i]
        if z["graph"] not in seen:
            seen.add(z["graph"])
            keep.append(i)
            if len(keep) == width:
                break
    return keep


def generate(v, dec, ports, neighbors, shift, raw, merged, bank):
    base = dec.offsets[:-1] + v["picks"]
    fine, broad = dec.costs(merged)

    def realize(ids):
        return attach(dec, dec.unpack(ids, fine, broad), bank, raw)

    original = realize(base)
    if any(
        original[k] != v[k]
        for k in ("slots", "actions", "operations", "mode", "stitches")
    ):
        raise ValueError("Changed original")
    parts, whole, stats = collect(base, neighbors, dec, ports)
    cls = dec.classes
    votes = cls[neighbors[:8]]
    rotated = cls[shift]
    valid = {}
    global_rows = dec.A[len(dec.keys) : dec.start, :].toarray()
    for change in sorted(parts | whole):
        g, j = np.array(change).T
        old = base[g]
        mask = cls[j] != cls[old]
        if not mask.any():
            stats["same_graph"] += 1
            continue
        ids = base.copy()
        ids[g] = j
        # Simultaneous balance was checked for each component. Verify global limits.
        limits = global_rows[:, ids].sum(1)
        if np.any(limits < dec.lo[len(dec.keys) : dec.start]) or np.any(
            limits > dec.hi[len(dec.keys) : dec.start]
        ):
            stats["global"] += 1
            continue
        loss = float((fine[j] - fine[old]).sum())
        if loss < -1e-4:
            raise ValueError("Unexpected improvement on original optimum")
        mean = loss / len(g)
        h = g[mask]
        new = cls[j[mask]]
        before = cls[base[h]]

        def evidence(matrix, h=h, new=new, before=before):
            cols = matrix[:, h]
            return float(
                np.log(
                    ((cols == new).sum(0) + 0.5) / ((cols == before).sum(0) + 0.5)
                ).mean()
            )

        vote = evidence(votes)
        valid[change] = {
            "graph": tuple(zip(h, new, strict=True)),
            "sum": -loss,
            "mean": -mean,
            "score": vote - mean,
            "vote": vote,
            "shift": evidence(rotated) - mean,
            "whole": vote - mean,
        }
    local = {k: v for k, v in valid.items() if k in parts}
    complete = {k: v for k, v in valid.items() if k in whole}
    stats.update(local_ok=len(local), whole_ok=len(complete))
    plans = [original]
    records = [{}]
    owners = {(): 0}

    def build(change):
        if change not in owners:
            ids = base.copy()
            for h, j in change:
                ids[h] = j
            plans.append(realize(ids))
            records.append(
                {
                    "diff": [list(x) for x in change],
                    "split": int(change not in whole),
                    "scores": {k: v for k, v in valid[change].items() if k != "graph"},
                }
            )
            owners[change] = len(plans) - 1
        return owners[change]

    single = {"base": 0}
    menus = {}
    for k in (*BLIND[1:], "sum", "mean"):
        best = choose(complete if k == "whole" else local, k, 3 if k in POOLS else 1)
        if k in BLIND:
            single[k] = build(best[0]) if best and valid[best[0]][k] > 0 else 0
        if k in POOLS:
            menus[k] = [0] + [build(c) for c in best]
    return {
        "plans": plans,
        "records": records,
        "single": single,
        "menus": menus,
        "stats": dict(stats),
    }


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, val = backbone(features, data, serial, plain, "val")
    orig = root / "typed_draw"
    prior, files = inputs(orig, "all", "plan_typed_links")
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if (
        protocol(data, plain, cfg) != read(fit.parent / "protocol.json")
        or m["source"] != digest(fit.parent / "protocol.json")
        or prior["fit"] != digest(fit / "done.json")
        or digest(orig / "all/done.json") != FROZEN[0]
        or not cfg["paired"] == prior["paired"] == val["paired"]
        or len(x) != 10000
        or len(q) != 500
    ):
        raise ValueError("Different models or split")
    keys, vocab, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([keys, vocab]) != compact([m["keys"], m["vocab"]]):
        raise ValueError("Wrong options")
    dec = Search(keys, vocab)
    ports = footprint(dec)
    y = y.numpy()
    sim = (normalize(q, dim=1) @ normalize(x, dim=1).T).numpy()
    if not np.isfinite(sim).all():
        raise ValueError("Invalid similarity")
    order = np.argsort(-sim, axis=1, kind="stable")[:, :64]
    scores = {}
    for k in ARMS:
        model = Slots(x.size(1), [range(j) for j in m["width"]])
        path = fit / (k + ".pt")
        if digest(path) != m["fits"][k]["hash"]:
            raise ValueError("Weights changed")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        z = torch.cat([model.net(q[:112]), model.net(q[112:])])
        scores[k] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(m["bank"])).numpy(),
        )
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "plan_typed_links",
                "train_typed_links",
                "train_pair_readout",
                "draw_forest_programs",
                "direct_gather_mode",
                "propose_bundle_graphs",
                "boundary_bundles",
                "decode_boundary_bundles",
                "read_bundle_roles",
            )
        ),
        "spec": digest(SPEC),
        "origin": FROZEN[0],
        "fit": prior["fit"],
        "paired": cfg["paired"],
    }

    def one(i):
        v = checked(orig, files, i)
        ids = order[i - 1]
        shifted = order[(i - 1 + 250) % 500, :8]
        runs = {
            k: generate(
                v["plans"][k],
                dec,
                ports,
                y[ids],
                y[shifted],
                a[i - 1],
                b[i - 1],
                m["bank"],
            )
            for k, (a, b) in scores.items()
        }
        return {
            "input": files[f"case_{i:03d}.json"],
            "neighbors": ids.tolist(),
            "rotated": shifted.tolist(),
            "runs": runs,
        }

    batch(root / "port_components", meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
