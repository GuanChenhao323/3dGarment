"""Jointly select boundary masks and seam bundles, using only the image scores."""

import argparse
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT
from boundary_bundles import compile_actions, load
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from seam_fragments import signature
from train_pair_readout import backbone


def covered(k, v):
    if len(k) == 1:
        return [(k[0], i) for i, z in enumerate(v) if z]
    return [(a, i) for s in v for a, i in zip(k, s[:2], strict=True)]


class Decoder:
    def __init__(self, keys, vocab):
        self.keys = keys
        self.vocab = vocab
        self.offsets = np.cumsum([0] + list(map(len, vocab)))
        self.groups = np.repeat(np.arange(len(keys)), list(map(len, vocab)))
        self.panels = np.array([len(k) == 1 for k in keys])
        col = 0
        ports = defaultdict(list)
        sizes = []
        counts = []
        for k, s in zip(keys, vocab, strict=True):
            if s[0]:
                raise ValueError("No skip token")
            for v in s:
                for p in covered(k, v):
                    ports[p].append((col, 1 if len(k) == 1 else -1))
                sizes.append(1 + len(v) if len(k) == 1 and v else 0)
                counts.append(len(v) if len(k) == 2 else 0)
                col += 1
        mat = []
        bounds = []

        def row(entries, lo, hi):
            mat.extend((len(bounds), j, x) for j, x in entries if x)
            bounds.append((lo, hi))

        for i, j in zip(self.offsets[:-1], self.offsets[1:], strict=True):
            row([(t, 1) for t in range(i, j)], 1, 1)
        row(enumerate(sizes), 0, LIMIT)
        row(enumerate(counts), 1, np.inf)
        self.start = len(bounds)
        for p in sorted(ports):
            row(ports[p], 0, 0)
        i, j, x = zip(*mat, strict=True)
        self.A = coo_matrix((x, (i, j)), shape=(len(bounds), col)).tocsc()
        self.lo, self.hi = np.array(bounds, dtype=float).T
        self.is_panel = self.panels[self.groups]
        self.ind = np.arange(col)

    def decode(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape != self.groups.shape or not np.isfinite(z).all():
            raise ValueError("Bad scores")
        best = np.array(
            [
                i + np.argmax(z[i:j])
                for i, j in zip(self.offsets[:-1], self.offsets[1:], strict=True)
            ]
        )
        # Normalize by the per-group maximum. Each feasible solution visits every group once.
        cost = z[best][self.groups] - z

        def result(ids, relaxed=False):
            selected = {
                k: s[i - j]
                for k, s, i, j in zip(
                    self.keys, self.vocab, ids, self.offsets[:-1], strict=True
                )
            }
            slack = self.A @ np.isin(self.ind, ids).astype(float)
            v = {
                "picks": (ids - self.offsets[:-1]).tolist(),
                "regret": round(float(cost[ids].sum()), 7),
                "mismatch": int(abs(slack[self.start :]).sum()),
            }
            if relaxed:
                # Keep panel lengths. Unused predicted sewing positions become free.
                used = {
                    p for k, s in selected.items() if len(k) == 2 for p in covered(k, s)
                }
                for k, value in selected.items():
                    if len(k) == 1:
                        selected[k] = [
                            int((k[0], i) in used) for i in range(len(value))
                        ]
            try:
                v["actions"] = compile_actions(selected)
            except ValueError as err:
                v["failure"] = str(err)
            return v

        raw = result(best)
        out = {"independent": raw}
        if "actions" in raw:
            return dict(out, fixed=raw, joint=raw)
        for fixed in (True, False):
            key = "fixed" if fixed else "joint"
            upper = np.ones(len(cost))
            lo = self.lo.copy()
            hi = self.hi.copy()
            if fixed:
                upper[self.is_panel] = 0
                upper[best[self.panels]] = 1
                hi[self.start :] = 1
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Unrecognized options detected.*threads.*"
                )
                sol = milp(
                    cost,
                    integrality=1,
                    bounds=Bounds(0, upper),
                    constraints=LinearConstraint(self.A, lo, hi),
                    options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
                )
            if not sol.success:
                if sol.status not in (1, 2):
                    raise ValueError(sol.message)
                out[key] = {
                    "failure": "infeasible" if sol.status == 2 else "node_limit"
                }
                continue
            binary = np.rint(sol.x)
            val = self.A @ binary
            if (
                np.any(val < lo)
                or np.any(val > hi)
                or np.any(binary > upper)
                or abs(binary @ cost - sol.fun) > 1e-5
            ):
                raise ValueError("Unverified solution")
            out[key] = result(np.flatnonzero(binary), fixed)
        return out


@torch.no_grad()
def run(features, data, serial, plain, fit, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    model, keys, vocab = load(fit, data, plain, cfg, x)
    decoder = Decoder(keys, vocab)
    if len(x) != 500 or not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Protocol")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "boundary_bundles",
                    "anonymous_pattern",
                    "train_aligned_quotas",
                    "train_pair_readout",
                )
            ),
            "fit": digest(fit / "all/done.json"),
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "decode_boundary_bundles")[1]
    files = {}
    stats = {}
    for i, logits in enumerate(
        model.net(x[112:500]).numpy()[: 8 if first else 388], 113
    ):
        name = f"case_{i:03d}.json"
        row = {"rank": i, "source": stamp, "plans": decoder.decode(logits)}
        for k, v in row["plans"].items():
            r = stats.setdefault(k, {"method": k, "n": 0, "valid": 0, "mismatch": 0})
            r["n"] += 1
            r["valid"] += int("actions" in v)
            r["mismatch"] += v.get("mismatch", 0)
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
        if i % 25 == 0:
            print(i, flush=True)
    print(stats, flush=True)
    finish(
        out, "first" if first else "all", files, {"counts.csv": list(stats.values())}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
