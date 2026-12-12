"""Exploratory restriction: tie binary decisions with identical training incidence."""

import argparse
from pathlib import Path

import numpy as np
from decode_image_incidence import Decoder
from fit_image_incidence import factors
from predict_stitch_program import digest, read, record_json
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_matrix, vstack


def equalities(inventory):
    if (
        not np.logical_or(inventory == 0, inventory == 1).all()
        or not inventory.any(0).all()
    ):
        raise ValueError("Invalid binary training labels")
    first = {}
    pairs = []
    for j, bits in enumerate(np.packbits(inventory.astype(bool), axis=0).T):
        i = first.setdefault(bits.tobytes(), j)
        if i != j:
            pairs.append((i, j))
    n = len(pairs)
    mat = csr_matrix(
        (
            np.tile([1, -1], n),
            (np.repeat(np.arange(n), 2), np.asarray(pairs, dtype=int).reshape(-1)),
        ),
        shape=(n, inventory.shape[1]),
    )
    if (csr_matrix(inventory, dtype=float) @ mat.T).nnz:
        raise ValueError("Excluded training pattern")
    return mat


def encode_graph(g, lut):
    if g["status"] != "ok":
        return None
    obj = {
        "panels": [
            {"name": k, "edges": [0] * n, "verts": [0] * n}
            for k, n in g["sizes"].items()
        ],
        "stitches": g["stitches"],
    }
    return [lut[k] for k in factors(obj)]


def obeys(active, tie):
    if active is None:
        return False
    x = np.zeros(tie.shape[1], int)
    x[active] = 1
    return not (tie @ x).any()


def run(fit, original, out, pilot):
    meta = read(fit / "protocol.json")
    base = read(original / "protocol.json")
    if (
        meta["pilot"] != pilot
        or base["fit"] != digest(fit / "protocol.json")
        or base["graphs"] != digest(original / "graphs.json")
        or any(
            meta["files"][k] != digest(fit / k) for k in ("prob.npy", "inventory.npy")
        )
    ):
        raise ValueError("Changed training or inference")
    decoder = Decoder(meta["vocabulary"])
    lut = {k: i for i, k in enumerate(decoder.v)}
    train = np.load(fit / "inventory.npy", allow_pickle=False)
    probs = np.load(fit / "prob.npy", allow_pickle=False)
    tie = equalities(train)
    decoder.matrix = vstack((decoder.matrix, tie), format="csr")
    decoder.eq = LinearConstraint(decoder.matrix, 0.0, 0.0)
    rows = []
    changed = 0
    for g, p in zip(read(original / "graphs.json"), probs, strict=True):
        s = decoder.scores(p)
        old = encode_graph(g["joint"], lut)
        control = encode_graph(g["retrieve"], lut)
        if not obeys(control, tie):
            raise ValueError("Lost retrieval baseline")
        # A feasible optimum of the relaxation also optimizes the restricted problem.
        if obeys(old, tie):
            rows.append(g)
            continue
        x = decoder.joint(s)
        if x is not None and (
            not obeys(x, tie)
            or s[x].sum() + 1e-5 < s[control].sum()
            or (old is not None and s[x].sum() > s[old].sum() + 1e-5)
        ):
            raise ValueError("Invalid restricted optimum")
        rows.append({**g, "joint": decoder.graph(x, "joint")})
        changed += 1
        if changed % 20 == 0:
            print(changed, flush=True)
    out.mkdir(exist_ok=False, parents=True)
    record_json(out / "graphs.json", rows)
    record_json(
        out / "protocol.json",
        {
            "pilot": pilot,
            "fit": base["fit"],
            "source": digest(original / "protocol.json"),
            "graphs": digest(out / "graphs.json"),
            "code": digest(Path(__file__)),
            "equalities": tie.shape[0],
            "refit": changed,
        },
    )
    print("complete", len(rows), tie.shape[0], changed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "original", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
