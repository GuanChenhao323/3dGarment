"""Spend four feasible plans on either individual assignments or distinct panel graphs."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import compile_actions, load
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, vstack
from seam_fragments import signature
from train_pair_readout import backbone

FIT = "17661f7e1c381d7d30eb4b19d6223fe53e0fc2327fdc6baad23341ed13bd46ca"
BLIND = "2be9c0bf753b5254a613fdd83d36eb2a31acb1e113abf76b30032280a10f83ca"
WIDTH = 4


class Search(Decoder):
    def __init__(self, keys, vocab):
        super().__init__(keys, vocab)
        # A graph records slot presence and every pair multiplicity, including loops.
        self.classes = np.array(
            [
                int(bool(v)) if len(k) == 1 else len(v)
                for k, s in zip(keys, vocab, strict=True)
                for v in s
            ]
        )
        _, self.codes = np.unique(
            np.column_stack([self.groups, self.classes]), axis=0, return_inverse=True
        )
        self.codes = self.codes.reshape(-1)

    def costs(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape != self.groups.shape or not np.isfinite(z).all():
            raise ValueError("Invalid logits")
        fine = np.maximum.reduceat(z, self.offsets[:-1])[self.groups] - z
        masses = np.full(len(self.ind), -np.inf)
        np.logaddexp.at(masses, self.codes, -fine)
        broad = -masses[self.codes]
        broad -= np.minimum.reduceat(broad, self.offsets[:-1])[self.groups]
        return fine, broad

    def unpack(self, ids, fine, broad):
        bits = np.isin(self.ind, ids).astype(float)
        totals = self.A @ bits
        if (
            len(ids) != len(self.keys)
            or np.any(totals < self.lo)
            or np.any(totals > self.hi)
        ):
            raise ValueError("Constraint mismatch")
        picks = (ids - self.offsets[:-1]).tolist()
        selected = {
            k: v[j] for k, v, j in zip(self.keys, self.vocab, picks, strict=True)
        }
        return {
            "picks": picks,
            "actions": compile_actions(selected),
            "fine": float(fine[ids].sum()),
            "broad": float(broad[ids].sum()),
        }

    def next_plan(self, cost, masks, lower):
        # Each term is nonnegative. No optimum costing <= cap can select a term > cap.
        mat = vstack([self.A, csc_matrix(np.array(masks, dtype=float))], format="csc")
        lo = np.r_[self.lo, np.full(len(masks), -np.inf)]
        hi = np.r_[self.hi, np.full(len(masks), len(self.keys) - 1.0)]
        cap = lower + 4.0
        while True:
            keep = np.flatnonzero(cost <= cap + 1e-6)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Unrecognized options detected.*threads.*"
                )
                sol = milp(
                    cost[keep],
                    integrality=1,
                    bounds=Bounds(0, 1),
                    constraints=LinearConstraint(mat[:, keep], lo, hi),
                    options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
                )
            if sol.status == 1:
                return None, "node_limit"
            if sol.success:
                ids = keep[np.flatnonzero(np.rint(sol.x))]
                score = cost[ids].sum()
                if (
                    abs(score - sol.fun) > 1e-5
                    or score < lower - 1e-5
                    or any(np.all(m[ids]) for m in masks)
                ):
                    raise ValueError("Invalid enumeration")
                if score <= cap or len(keep) == len(cost):
                    return ids, None
                cap = float(score) + 1e-5
            elif sol.status == 2:
                if len(keep) == len(cost):
                    return None, "exhausted"
                cap *= 2
            else:
                raise RuntimeError(sol.message)

    def propose(self, z, original):
        fine, broad = self.costs(z)
        init = np.asarray(original["picks"]) + self.offsets[:-1]
        base = self.unpack(init, fine, broad)
        if (
            base["actions"] != original["actions"]
            or abs(base["fine"] - original["regret"]) > 1e-5
        ):
            raise ValueError("Original plan changed")
        out = {}
        for mode, labels in (("ordinary", self.ind), ("graphs", self.codes)):
            candidates = [base]
            masks = [np.isin(labels, labels[init])]
            stop = "width"
            while len(candidates) < WIDTH:
                ids, err = self.next_plan(fine, masks, candidates[-1]["fine"])
                if err:
                    stop = err
                    break
                candidates.append(self.unpack(ids, fine, broad))
                masks.append(np.isin(labels, labels[ids]))
            choice = min(
                range(len(candidates)),
                key=lambda j: (candidates[j]["broad"], candidates[j]["fine"], j),
            )
            out[mode] = {"candidates": candidates, "choice": choice, "stop": stop}
        return out


@torch.no_grad()
def run(features, data, serial, plain, root, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = root / "fit"
    blind = root / "blind"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(fit / "all/done.json") != FIT
        or digest(blind / "all/done.json") != BLIND
    ):
        raise ValueError("Wrong study")
    meta, files = inputs(blind, "all", "decode_boundary_bundles")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    if meta["fit"] != FIT or meta["paired"] != cfg["paired"] or len(x) != 500:
        raise ValueError("Unpaired features")
    decoder = Search(keys, vocab)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "fit": FIT,
            "baseline": BLIND,
            "paired": cfg["paired"],
            "width": WIDTH,
            "helpers": signature(
                (
                    "decode_boundary_bundles",
                    "train_pair_readout",
                    "boundary_bundles",
                    "anonymous_pattern",
                    "train_aligned_quotas",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "propose_bundle_graphs")[1]
    saved = {}
    counts = {}
    for i, z in enumerate(net.net(x[112:500]).numpy()[: 8 if first else 388], 113):
        name = f"case_{i:03d}.json"
        base = checked(blind, files, i)["plans"]["joint"]
        if old and i <= 120:
            item = checked(out, old, i)
            if item["input"] != files[name]:
                raise ValueError("Pilot input")
        else:
            item = {
                "source": h,
                "rank": i,
                "input": files[name],
                "plans": decoder.propose(z, base),
            }
            record_json(out / name, item)
        for k, r in item["plans"].items():
            stats = counts.setdefault(
                k,
                {
                    "method": k,
                    "n": 0,
                    "candidates": 0,
                    "changed": 0,
                    "node_limit": 0,
                    "exhausted": 0,
                },
            )
            stats["n"] += 1
            stats["candidates"] += len(r["candidates"])
            stats["changed"] += int(r["choice"] != 0)
            if r["stop"] != "width":
                stats[r["stop"]] += 1
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print(i, flush=True)
    print(counts, flush=True)
    finish(
        out, "first" if first else "all", saved, {"counts.csv": list(counts.values())}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
