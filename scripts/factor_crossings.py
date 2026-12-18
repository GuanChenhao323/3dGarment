"""Allow unseen boundary combinations while preserving both endpoint marginals."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import WIDTH, Search
from seam_fragments import signature
from train_interface_swaps import FIT, side

SPEC = Path("docs/factor-crossings.md")
SOURCE = "88af68e3ebd3dc2fb45ad35ead425e1baff57028ae8ff912702be1e79e114e9f"
METHODS = ("original", "restricted", "open")


def split(v):
    if not v or any(len({s[j] for s in v}) != len(v) for j in (0, 1)):
        raise ValueError("Need nonempty distinct endpoints")
    order = sorted(v, key=lambda s: (s[2], s[0]))
    right = sorted((f, j) for _, j, f in v)
    key = tuple((f, right.index((f, j))) for _, j, f in order)
    return key, tuple(i for i, _, _ in order), tuple(j for _, j in right)


def assemble(key, left, right):
    if not len(left) == len(right) == len(key):
        raise ValueError("Unequal endpoint counts")
    v = tuple(sorted((x, right[r], f) for (f, r), x in zip(key, left, strict=True)))
    if split(v) != (key, left, right):
        raise ValueError("Crossing did not round trip")
    return v


class Factor:
    def __init__(self, vocab):
        if vocab[0] or len(set(vocab)) != len(vocab):
            raise ValueError("Invalid option list")
        parts = defaultdict(list)
        for i, v in enumerate(vocab[1:], 1):
            k, x, y = split(v)
            parts[k].append((x, y, i))
        ids = {v: i for i, v in enumerate(vocab)}
        self.terms = []
        for k, rows in parts.items():
            u, w = defaultdict(list), defaultdict(list)
            for x, y, i in rows:
                u[x].append(i)
                w[y].append(i)
            entries = []
            for x, y in product(u, w):
                v = assemble(k, x, y)
                entries.append((ids.setdefault(v, len(ids)), x, y))
            self.terms.append((u, w, entries))
        self.extended = list(ids)
        self.original = len(vocab)
        if sum(len(t[2]) for t in self.terms) != len(ids) - 1:
            raise ValueError("Ambiguous bundle signature")

    def apply(self, z):
        if z.shape != (self.original,):
            raise ValueError("Wrong logit vector")
        out = np.full(len(self.extended), np.nan)
        out[0] = z[0]
        for u, w, entries in self.terms:
            a = {k: np.logaddexp.reduce(z[ix]) for k, ix in u.items()}
            b = {k: np.logaddexp.reduce(z[ix]) for k, ix in w.items()}
            total = np.logaddexp.reduce(list(a.values()))
            for i, x, y in entries:
                out[i] = a[x] + b[y] - total
        if (
            not np.isfinite(out).all()
            or abs(np.logaddexp.reduce(z) - np.logaddexp.reduce(out)) > 1e-8
        ):
            raise ValueError("Changed total mass")
        return out


def menu(root):
    path = root / "quadrant_fit/all/done.json"
    if digest(path) != FIT:
        raise ValueError("Training vocabulary drift")
    m = read(path)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(v) if len(k) == 1 else tuple(map(tuple, v)) for v in seq]
        for k, seq in zip(keys, m["vocab"], strict=True)
    ]
    factors = {
        i: Factor(v)
        for i, (k, v) in enumerate(zip(keys, vocab, strict=True))
        if len(k) == 2 and side(k[0]) != side(k[1])
    }
    large = [factors[i].extended if i in factors else v for i, v in enumerate(vocab)]
    return Search(keys, vocab), Search(keys, large), factors


def vectors(old, factors, z):
    parts = []
    small = []
    for i, (a, b) in enumerate(zip(old.offsets[:-1], old.offsets[1:], strict=True)):
        x = z[a:b]
        v = factors[i].apply(x) if i in factors else x
        parts.append(v)
        small.append(v[: len(x)])
    return {
        "original": z,
        "restricted": np.concatenate(small),
        "open": np.concatenate(parts),
    }


def propose(dec, z, sizes, prior=None):
    fine, broad = dec.costs(z)
    result = []
    masks = [np.zeros(len(fine), dtype=bool)]
    lower = 0.0
    stop = "width"
    for j in range(WIDTH):
        if j == 0 and prior is not None:
            ids = dec.offsets[:-1] + np.array(prior["picks"])
        else:
            ids, err = dec.next_plan(fine, masks, lower)
            if err:
                stop = err
                break
        lower = float(fine[ids].sum())
        masks.append(np.isin(dec.codes, dec.codes[ids]))
        try:
            plan = dec.unpack(ids, fine, broad)
        except ValueError as e:
            if str(e) not in ("Too many actions", "Too many open seams"):
                raise
            plan = {
                "failure": str(e),
                "picks": (ids - dec.offsets[:-1]).tolist(),
                "fine": lower,
            }
        if (
            j == 0
            and prior is not None
            and (
                plan.get("actions") != prior["actions"]
                or abs(lower - prior["regret"]) > 1e-5
            )
        ):
            raise ValueError("Changed original")
        plan["added"] = int((np.asarray(plan["picks"]) >= sizes).sum())
        result.append(plan)
    return {"plans": result, "stop": stop}


def run(root, first):
    private(root)
    src = root / "swap_plans"
    meta, idx = inputs(src, "all", "decode_interface_swaps")
    if (
        digest(src / "all/done.json") != SOURCE
        or digest(root / "swap_fit/all/done.json") != meta["fit"]
        or WIDTH != 4
    ):
        raise ValueError("Source changed")
    old, large, factors = menu(root)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "decode_interface_swaps",
                    "propose_bundle_graphs",
                    "decode_boundary_bundles",
                    "boundary_bundles",
                    "train_interface_swaps",
                    "marginal_draw",
                )
            ),
        },
        "spec": digest(SPEC),
        "plans": SOURCE,
        "fit": FIT,
        "sizes": [len(old.ind), len(large.ind)],
        "expanded": sum(len(f.extended) > f.original for f in factors.values()),
        "crossings": len(factors),
    }
    rows = []
    sizes = np.diff(old.offsets)
    for i in PILOT if first else range(1, 501):
        rec = checked(src, idx, i)
        logits = vectors(old, factors, np.array(rec["logits"]["vertical"], float))
        cases = {
            m: propose(
                large if m == "open" else old,
                z,
                sizes,
                rec["plans"]["vertical"] if m == "original" else None,
            )
            for m, z in logits.items()
        }
        rows.append({"rank": i, "input": idx[f"case_{i:03d}.json"], "methods": cases})
        if i % 100 == 0:
            print("decoded", i, flush=True)
    seal(root / "crossing_plans", stamp, rows, first)
    print(
        "Options",
        stamp["sizes"],
        stamp["expanded"],
        "of",
        len(factors),
        "slots expanded",
    )
    for m in METHODS:
        print(
            m,
            len(rows),
            sum(len(r["methods"][m]["plans"]) for r in rows),
            sum(any(v["added"] for v in r["methods"][m]["plans"]) for r in rows),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
