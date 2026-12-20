"""Predict observed image features from graphs and compose disjoint balanced changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import MAX_LIVE
from direct_gather_mode import finish
from draw_port_components import collect, footprint
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from scipy.linalg import solve_triangular
from seam_fragments import signature
from torch.nn.functional import normalize
from train_typed_links import pool

from experiments.structure import evaluate_exchange as earlier
from experiments.structure import exchanged_training as fit
from sewable.gen.stitch_program import compact

STUDY = "visual_residual"
SPEC = Path("docs/visual-residual.md")
FIT = "a4b593e2820ad366a08ba8598152c99bbeb3444450d76c73527dbb4e1f1216ca"
METHODS = ("typed", "joint", "single", "white", "raw", "shift")


def regression(codes, x, n):
    W = fit.ridge(codes, x, n)
    A = fit.indicators(codes, n)
    r = x - A @ W
    b = r.mean(0)
    r -= b
    c = (r.T @ r) / len(r)
    C = 0.9 * c + 0.1 * np.eye(len(c)) * np.trace(c) / len(c)
    return W, b, np.linalg.cholesky(C)


def whiten(x, L):
    return solve_triangular(L, x.T, lower=True).T


@torch.no_grad()
def workspace(features, data, serial, plain, root, paired):
    x, files, meta, fits, dec = earlier.workspace(
        features, data, serial, plain, root, paired
    )
    _, train, cfg = fit.backbone(features, data, serial, plain, "train")
    keys, vocab, y, _ = fit.train_rows(data, paired, cfg, 10000)
    if dec.keys != keys or dec.vocab != vocab:
        raise ValueError("Source drift")
    y = y.numpy()
    codes = dec.codes[y]
    W, b, L = regression(codes, train.numpy(), int(dec.codes.max() + 1))
    if any(v["info"]["map"] != fit.checksum(W) for v in fits["fits"].values()):
        raise ValueError("Unmatched regression")
    sim = (normalize(x, dim=1) @ normalize(train, dim=1).T).numpy()
    neighbors = np.argsort(-sim, axis=1, kind="stable")[:, :64]
    net = fit.Slots(x.size(1), [range(i) for i in meta["width"]])
    f = root / "typed_fit/all/typed.pt"
    if digest(f) != meta["fits"]["typed"]["hash"]:
        raise ValueError("Changed planner")
    net.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    net.eval()
    z = torch.cat([net.net(x[:112]), net.net(x[112:])])
    merged = pool(z, torch.tensor(meta["parent"]), len(meta["bank"])).numpy()
    q = x.numpy() - b
    return {
        "dec": dec,
        "files": files,
        "bank": meta["bank"],
        "merged": merged,
        "z": z.numpy(),
        "y": y,
        "ports": footprint(dec),
        "neighbors": neighbors,
        "catalog": set(map(tuple, codes)),
        "spaces": ((W, q), (whiten(W, L), whiten(q, L))),
    }


def pairs(groups, counts, lo, hi):
    # Index zero is a no-op. Include all feasible doubles even if a singleton
    # exceeds a global bound. Two changes cannot modify the same decision.
    a, b = np.triu_indices(len(groups), 1)
    keep = np.array(
        [groups[i].isdisjoint(groups[j]) for i, j in zip(a, b, strict=True)], bool
    )
    a = np.r_[0, a[keep]]
    b = np.r_[0, b[keep]]
    joint = counts[a] + counts[b] - counts[0]
    ok = ((joint >= lo) & (joint <= hi)).all(1)
    if not ok[0]:
        raise ValueError("Invalid starting assignment")
    return a[ok], b[ok]


def diffscore(d, r, a, b):
    gram = d @ d.T
    cost = 0.5 * gram.diagonal() - d @ r
    return cost[a] + cost[b] + gram[a, b]


def menu(v, dec, ports, donors, merged, spaces, j):
    start = dec.offsets[:-1] + v["picks"]
    comp, _, _ = collect(start, donors, dec, ports)
    changes = [()] + [
        c
        for c in sorted(comp)
        if any(dec.codes[start[g]] != dec.codes[h] for g, h in c)
    ]
    ids = np.tile(start, (len(changes), 1))
    groups = []
    for i, c in enumerate(changes):
        groups.append(set())
        for g, h in c:
            ids[i, g] = h
            groups[-1].add(g)
    sl = slice(len(dec.keys), dec.start)
    counts = dec.A[sl].toarray()[:, ids].sum(2).T
    hi = dec.hi[sl].copy()
    hi[1] = min(hi[1], MAX_LIVE)
    a, b = pairs(groups, counts, dec.lo[sl], hi)
    fine, broad = dec.costs(merged)
    loss = fine[ids].sum(1) - fine[start].sum()
    regret = loss[a] + loss[b]
    if regret.min() < -1e-4:
        raise ValueError("Better than optimum")
    cs = dec.codes[start]

    def change(W):
        D = np.zeros((len(changes), W.shape[1]))
        for i, c in enumerate(changes[1:], 1):
            g, h = np.asarray(c).T
            D[i] = (W[dec.codes[h]] - W[cs[g]]).sum(0)
        return D

    (W, x), (U, q) = spaces
    w0 = W[cs].sum(0)
    u0 = U[cs].sum(0)
    d = change(U)
    raw = diffscore(change(W), x[j] - w0, a, b)
    white = diffscore(d, q[j] - u0, a, b)
    wrong = diffscore(d, q[(j + 250) % 500] - u0, a, b)
    joint = white + regret
    scores = {
        "raw": raw,
        "white": white,
        "shift": wrong + regret,
        "joint": joint,
        "single": np.where(a == 0, joint, np.inf),
    }
    picks = {"typed": 0}
    for k, z in scores.items():
        picks[k] = int(np.lexsort((np.arange(len(z)), regret, z))[0])
    return changes, a, b, scores, regret, picks, (fine, broad)


def edit(start, changes, i, k):
    ids = start.copy()
    for v in (i, k):
        for g, h in changes[v]:
            ids[g] = h
    return ids


def compare(space, anchor, candidate, j):
    W, x = space

    def energy(ids):
        r = x[j] - W[ids].sum(0)
        return 0.5 * float(r @ r)

    return energy(candidate) - energy(anchor)


def generate(v, ws, j):
    dec = ws["dec"]
    changes, a, b, scores, cost, picks, weights = menu(
        v,
        dec,
        ws["ports"],
        ws["y"][ws["neighbors"][j]],
        ws["merged"][j],
        ws["spaces"],
        j,
    )
    anchor = dec.offsets[:-1] + v["picks"]
    plans = {}
    details = {}
    outside = {}
    for k, t in picks.items():
        ids = edit(anchor, changes, a[t], b[t])
        p = attach(dec, dec.unpack(ids, *weights), ws["bank"], ws["z"][j])
        if k == "typed" and any(
            json.loads(compact(p[h])) != v[h]
            for h in ("actions", "slots", "operations", "stitches", "mode")
        ):
            raise ValueError("Original mismatch")
        lookup = dec.codes[ids]
        delta = p["fine"] - float(weights[0][anchor].sum())
        if abs(delta - cost[t]) > 1e-6:
            raise ValueError("Regret drift")
        if k != "typed":
            direct = compare(
                ws["spaces"][int(k != "raw")],
                dec.codes[anchor],
                lookup,
                (j + 250) % 500 if k == "shift" else j,
            )
            if k in ("joint", "single", "shift"):
                direct += delta
            if abs(direct - scores[k][t]) > 1e-6:
                raise ValueError("Energy drift")
        plans[k] = p
        outside[k] = int(tuple(lookup) not in ws["catalog"])
        details[k] = {
            "index": t,
            "pieces": int(a[t] > 0) + int(b[t] > 0),
            "cost": float(cost[t]),
        }
    return {
        "plans": plans,
        "outside": outside,
        "details": details,
        "components": changes,
        "size": len(a),
        "singles": int((a == 0).sum()),
        "indices": fit.checksum(np.stack([a, b])),
        "scores": fit.checksum(
            np.stack([scores[k] for k in ("raw", "white", "joint", "shift")])
        ),
    }


def stamp(root, paired):
    f = root / fit.STUDY / "all/done.json"
    if digest(f) != FIT:
        raise ValueError("Unknown training recipe")
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": FIT,
        "paired": digest(paired / "paired.json"),
        "draw": earlier.DRAW,
        "helpers": signature(
            (
                "draw_port_components",
                "plan_typed_links",
                "train_typed_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "boundary_bundles",
                "train_pair_readout",
                "read_bundle_roles",
                "anonymous_pattern",
            )
        ),
        "sources": [digest(Path(m.__file__)) for m in (earlier, earlier.historic, fit)],
    }


def run(features, data, serial, plain, root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = root / STUDY / "execute"
    part = "first" if first else "all"
    ws = workspace(features, data, serial, plain, root, paired)
    src = stamp(root, paired)
    if first:
        d.mkdir(parents=True, exist_ok=True)
        record_json(d / "protocol.json", src)
    else:
        earlier.base.check(d, "first")
        if read(d / "protocol.json") != src:
            raise ValueError("Changed pilot")
    if published:
        earlier.base.check(d, part)
    saved = {}
    counts = []
    for i in PILOT if first else range(1, 501):
        f = f"case_{i:03d}.json"
        v = checked(root / "typed_draw", ws["files"], i)["plans"]["typed"]
        result = generate(v, ws, i - 1)
        counts.append(result["size"])
        obj = json.loads(
            compact(
                {
                    "rank": i,
                    "input": ws["files"][f],
                    "source": digest(d / "protocol.json"),
                    **result,
                }
            )
        )
        if published or not first and i in PILOT:
            if read(d / f) != obj:
                raise ValueError("Different output")
        else:
            record_json(d / f, obj)
        saved[f] = digest(d / f)
        if len(saved) % 100 == 0:
            print("executed", len(saved), flush=True)
    if not published:
        finish(d, part, saved)
    print(part, sum(counts), max(counts), digest(d / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        group.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
